"""The FWI reduced functional, differentiated by either adjoint.

``FullWaveformInversion.reduced_functional`` returns one
:class:`~spyro.reduced_functionals.FWIReducedFunctional` whichever adjoint
differentiates it: the automated adjoint replays a pyadjoint tape, the
UFL-derived one re-runs the forward and integrates the adjoint derived from
the forward residual. Both differentiate the same discrete forward, so they
must agree on the functional and on its derivative to rounding, and an
inversion run on either must follow the same path.

The tolerance between the two backends is round-off: the tape and the
UFL-derived adjoint assemble the same discrete adjoint operators in different
orders, and that difference accumulates over the time steps. The values
measured on these problems are about 1e-16 for the functional and 1e-13 for
the derivatives, against the 1e-12 and 1e-10 the tests ask for.
"""

from copy import deepcopy

import firedrake as fire
import numpy as np
import pytest
from pyadjoint import taylor_test

import spyro
from spyro.reduced_functionals import FWIReducedFunctional
from spyro.utils.physical_parameters import as_list
from spyro.utils.typing import AbsorbingBCsType, AdjointType

Parameter = spyro.ElasticMaterialParameter
AUTOMATED = AdjointType.AUTOMATED_ADJOINT
UFL = AdjointType.UFL_DERIVED_ADJOINT

ACOUSTIC_GUESS = 2.5
ACOUSTIC_REAL = 3.0
ELASTIC_GUESS = {"density": 2.0, "p_wave_velocity": 2.5, "s_wave_velocity": 1.2}
ELASTIC_REAL = {"density": 2.2, "p_wave_velocity": 3.0, "s_wave_velocity": 1.5}
ELASTIC_VMIN = [1.0, 1.5, 0.5]
ELASTIC_VMAX = [3.0, 4.0, 2.5]

#: Inversions built by the running test. Each owns the ensemble communicator
#: its mesh is built on, which is freed with it, so the fields a test still
#: compares must not outlive it: they are kept until the test ends.
ALIVE: list = []


def build_dictionary(
    sources: list | None = None, parallelism: str = "automatic"
) -> dict:
    """Return a small acoustic FWI configuration of 151 time steps.

    Parameters
    ----------
    sources : list of tuple, optional
        Source locations. Defaults to one source.
    parallelism : str, optional
        Parallelism type of the shots.

    Returns
    -------
    dict
        Model dictionary.
    """
    return {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 1,
            "dimension": 2,
        },
        "parallelism": {"type": parallelism},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": sources or [(-0.1, 0.5)],
            "frequency": 4.0,
            "delay": 0.0,
            "delay_type": "time",
            "receiver_locations": [(-0.2, 0.25), (-0.2, 0.75)],
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.3,
            "dt": 0.002,
            "amplitude": 1.0,
            "output_frequency": 1000,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
    }


def build_elastic_dictionary(material: dict, **kwargs: object) -> dict:
    """Return the same configuration for an isotropic elastic medium.

    Parameters
    ----------
    material : dict
        Density and the two wave speeds the solver is built from.
    **kwargs
        Passed to :func:`build_dictionary`.

    Returns
    -------
    dict
        Model dictionary.
    """
    dictionary = build_dictionary(**kwargs)
    dictionary["acquisition"]["amplitude"] = np.array([0.0, 1.0])
    dictionary["time_axis"].pop("amplitude")
    dictionary["synthetic_data"] = {
        "type": "object",
        **material,
        "real_velocity_file": None,
    }
    return dictionary


def build_inversion(
    elastic: bool, mesh_file: str | None = None, **kwargs: object
) -> spyro.FullWaveformInversion:
    """Return an inversion with its observed data generated.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    mesh_file : str, optional
        Mesh file of the square to read, for both the real and the guess
        model. ``None`` (the default) builds a Firedrake mesh of 0.25 km
        triangles.
    **kwargs
        Passed to :func:`build_dictionary`.

    Returns
    -------
    spyro.FullWaveformInversion
        The inversion, at its starting model.
    """
    if elastic:
        fwi = spyro.FullWaveformInversion(
            dictionary=build_elastic_dictionary(ELASTIC_GUESS, **kwargs),
            wave_class=spyro.IsotropicWave,
        )
    else:
        fwi = spyro.FullWaveformInversion(dictionary=build_dictionary(**kwargs))
    mesh = (
        {"edge_length": 0.25}
        if mesh_file is None
        else {"mesh_type": "file", "mesh_file": mesh_file}
    )
    fwi.set_real_mesh(input_mesh_parameters=dict(mesh))
    if elastic:
        fwi.set_real_model(
            {Parameter(name): value for name, value in ELASTIC_REAL.items()}
        )
    else:
        fwi.set_real_model(ACOUSTIC_REAL)
    fwi.generate_real_shot_record(save_shot_record=False)
    fwi.set_guess_mesh(input_mesh_parameters=dict(mesh))
    if not elastic:
        fwi.set_guess_velocity_model(constant=ACOUSTIC_GUESS)
    ALIVE.append(fwi)
    return fwi


def current_point(functional: FWIReducedFunctional) -> object:
    """Return copies of where the controls stand, shaped like the controls.

    Parameters
    ----------
    functional : FWIReducedFunctional
        The functional.

    Returns
    -------
    firedrake.Function or list of firedrake.Function
        One value per control.
    """
    values = [c.tape_value().copy(deepcopy=True) for c in functional.controls]
    return functional.controls.delist(values)


def directions(functional: FWIReducedFunctional, seed: int = 7) -> object:
    """Return a random direction per control, a tenth of its size.

    Parameters
    ----------
    functional : FWIReducedFunctional
        The functional.
    seed : int, optional
        Seed of the generator.

    Returns
    -------
    firedrake.Function or list of firedrake.Function
        One direction per control.
    """
    rng = np.random.default_rng(seed)
    result = []
    for control in functional.controls:
        value = control.tape_value()
        h = fire.Function(value.function_space())
        h.dat.data_wo[:] = 0.1 * value.dat.data_ro * rng.random(value.dat.data_ro.shape)
        result.append(h)
    return functional.controls.delist(result)


def relative_error(actual: object, expected: object) -> float:
    """Return the relative l2 error of two fields' coefficients.

    Parameters
    ----------
    actual, expected : firedrake.Function or firedrake.Cofunction
        Fields on the same partition.

    Returns
    -------
    float
        ``|actual - expected| / |expected|``, over the spatial ranks.
    """
    a = actual.dat.data_ro
    b = expected.dat.data_ro
    comm = expected.function_space().mesh().comm
    difference = comm.allreduce(float(np.vdot(a - b, a - b)))
    reference = comm.allreduce(float(np.vdot(b, b)))
    return float(np.sqrt(difference / reference))


@pytest.fixture(autouse=True)
def run_in_tmp_path(tmp_path: object, monkeypatch: object) -> object:
    """Run every test in its own directory, for the files inversions write.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The directory.
    monkeypatch : pytest.MonkeyPatch
        Changes into it.

    Yields
    ------
    None
        The test runs, then the inversions it built are released.
    """
    monkeypatch.chdir(tmp_path)
    yield
    ALIVE.clear()


@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
def test_backends_agree_on_value_and_derivative(elastic: bool) -> None:
    """Both adjoints give the same functional and the same derivative.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    derivatives = {}
    values = {}
    for adjoint_type in (AUTOMATED, UFL):
        fwi = build_inversion(elastic)
        functional = fwi.reduced_functional(adjoint_type=adjoint_type)
        assert isinstance(functional, FWIReducedFunctional)
        values[adjoint_type] = functional.value
        derivatives[adjoint_type] = functional.derivative()
        names = functional.control_parameter_names
    assert values[UFL] == pytest.approx(values[AUTOMATED], rel=1e-12, abs=0.0)
    expected = len(ELASTIC_GUESS) if elastic else 1
    assert len(names) == expected
    for ufl, tape in zip(as_list(derivatives[UFL]), as_list(derivatives[AUTOMATED])):
        assert isinstance(ufl, fire.Cofunction)
        assert relative_error(ufl, tape) <= 1e-10


@pytest.mark.parametrize(
    "elastic, active",
    [
        (False, None),
        (True, [Parameter.P_WAVE_VELOCITY, Parameter.S_WAVE_VELOCITY]),
        (True, [Parameter.S_WAVE_VELOCITY]),
    ],
    ids=["acoustic", "elastic-vp-vs", "elastic-vs"],
)
def test_ufl_taylor(elastic: bool, active: list | None) -> None:
    """The UFL-derived derivative has a second-order Taylor remainder.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    active : list of enum.Enum or None
        Controls exposed, ``None`` for all of them.
    """
    fwi = build_inversion(elastic)
    functional = fwi.reduced_functional(adjoint_type=UFL, active=active)
    if active is not None:
        assert functional.control_parameter_names == active
    rate = taylor_test(functional, current_point(functional), directions(functional))
    assert rate > 1.9, rate


def test_partial_holds_the_other_controls() -> None:
    """A partial functional moves its controls only, on the same forward.

    The density and the p-wave velocity of an s-wave-velocity stage stay
    where the complete functional left them, whatever the stage evaluates.
    """
    fwi = build_inversion(True)
    functional = fwi.reduced_functional(adjoint_type=UFL)
    complete = current_point(functional)
    stage = functional.partial(Parameter.S_WAVE_VELOCITY)
    assert stage.value is None
    shifted = current_point(stage)
    shifted.assign(1.1 * shifted)
    stage(shifted)
    assert stage.value != functional.value
    for name, value in zip(functional.control_parameter_names, complete):
        field = fwi.wave.physical_parameters[name]
        if name is Parameter.S_WAVE_VELOCITY:
            assert np.allclose(field.dat.data_ro, shifted.dat.data_ro)
        else:
            assert np.array_equal(field.dat.data_ro, value.dat.data_ro)
    with pytest.raises(ValueError, match="not controls"):
        stage.partial(Parameter.DENSITY)


@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
@pytest.mark.parametrize(
    "settings",
    [
        {"checkpointing": True},
        {"checkpointing": True, "snapshots": 2},
        {"checkpointing": True, "snapshots": 5},
        {"checkpointing": True, "snapshots": 20},
        {"checkpointing": True, "snapshots": 5, "storage": "DISK"},
        {"store_forward": False},
        {"checkpointing": True, "snapshots": 5, "store_forward": False},
    ],
    ids=[
        "single",
        "mixed2",
        "mixed5",
        "mixed20",
        "disk5",
        "no-store",
        "mixed5-no-store",
    ],
)
def test_ufl_checkpointing_matches_full_storage(
    elastic: bool, settings: dict, tmp_path: object
) -> None:
    """Checkpointed or recomputed forwards give the stored forward's results.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    settings : dict
        Settings of the UFL-derived adjoint.
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    reference = build_inversion(elastic).reduced_functional(adjoint_type=UFL)
    expected = as_list(reference.derivative())

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    fwi = build_inversion(elastic)
    functional = fwi.reduced_functional(
        adjoint_type=UFL, scratch=str(scratch), **settings
    )
    assert functional.value == pytest.approx(reference.value, rel=1e-12, abs=0.0)
    # Twice: the first sweep consumes what the forward left, so the second
    # runs the forward again.
    for _ in range(2):
        actual = as_list(functional.derivative())
        for a, b in zip(actual, expected):
            assert relative_error(a, b) <= 1e-12
        assert not list(scratch.iterdir()), "disk checkpoints were left behind"


@pytest.mark.parametrize("adjoint_type", [AUTOMATED, UFL], ids=["automated", "ufl"])
def test_mixed_checkpointing_taylor(adjoint_type: AdjointType) -> None:
    """Both adjoints converge at second order with a mixed schedule.

    Parameters
    ----------
    adjoint_type : AdjointType
        The adjoint.
    """
    fwi = build_inversion(True)
    functional = fwi.reduced_functional(
        adjoint_type=adjoint_type,
        checkpointing=True,
        snapshots=3,
        control_parameters=[Parameter.P_WAVE_VELOCITY, Parameter.S_WAVE_VELOCITY],
    )
    rate = taylor_test(functional, current_point(functional), directions(functional))
    assert rate > 1.9, rate


def test_mixed_checkpointing_backends_agree() -> None:
    """With mixed schedules, both adjoints still give the same derivative."""
    results = {}
    for adjoint_type in (AUTOMATED, UFL):
        fwi = build_inversion(True)
        functional = fwi.reduced_functional(
            adjoint_type=adjoint_type, checkpointing=True, snapshots=4
        )
        results[adjoint_type] = (functional.value, functional.derivative())
    assert results[UFL][0] == pytest.approx(results[AUTOMATED][0], rel=1e-12, abs=0.0)
    for ufl, tape in zip(as_list(results[UFL][1]), as_list(results[AUTOMATED][1])):
        assert relative_error(ufl, tape) <= 1e-10


@pytest.mark.newer_firedrake
@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
def test_run_fwi_ufl_follows_the_automated_path(elastic: bool) -> None:
    """``run_fwi`` takes the same TAO iterates under either adjoint.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    vmin, vmax = (ELASTIC_VMIN, ELASTIC_VMAX) if elastic else (2.0, 3.5)
    histories = {}
    results = {}
    for adjoint_type in (AUTOMATED, UFL):
        fwi = build_inversion(elastic)
        result = fwi.run_fwi(adjoint_type=adjoint_type, vmin=vmin, vmax=vmax, maxiter=3)
        histories[adjoint_type] = np.array(fwi.functional_history)
        results[adjoint_type] = [r.dat.data_ro.copy() for r in as_list(result)]
        assert fwi.current_iteration == len(fwi.functional_history) - 1
    assert len(histories[UFL]) == len(histories[AUTOMATED]) > 1
    np.testing.assert_allclose(histories[UFL], histories[AUTOMATED], rtol=1e-9)
    assert histories[UFL][-1] < histories[UFL][0]
    for ufl, tape in zip(results[UFL], results[AUTOMATED]):
        np.testing.assert_allclose(ufl, tape, rtol=1e-9)


@pytest.mark.newer_firedrake
@pytest.mark.parametrize(
    "stages, iterations",
    [
        ([Parameter.S_WAVE_VELOCITY, Parameter.P_WAVE_VELOCITY], 4),
        (
            [
                (Parameter.S_WAVE_VELOCITY, 2),
                ((Parameter.S_WAVE_VELOCITY, Parameter.P_WAVE_VELOCITY), 2),
            ],
            4,
        ),
    ],
    ids=["s-then-p", "s-then-sp"],
)
@pytest.mark.parametrize(
    "settings",
    [{}, {"checkpointing": True, "snapshots": 5}],
    ids=["stored", "mixed5"],
)
def test_ufl_stages(
    stages: list, iterations: int, settings: dict, monkeypatch: object
) -> None:
    """Stages under the UFL-derived adjoint hold, number and match the tape.

    Parameters
    ----------
    stages : list
        Stages as ``run_fwi`` takes them.
    iterations : int
        Iterations of the whole run.
    settings : dict
        Checkpointing settings, given to both adjoints.
    monkeypatch : pytest.MonkeyPatch
        Observes the fields each stage leaves.
    """
    from spyro.tools import optimization

    histories = {}
    results = {}
    for adjoint_type in (AUTOMATED, UFL):
        fwi = build_inversion(True)
        real_minimize = optimization.minimize_with_tao
        held = []

        def observed_minimize(functional: object, **kwargs: object) -> list:
            """Run a stage, and record what it left on the inactive fields.

            Parameters
            ----------
            functional : FWIReducedFunctional
                The stage's functional.
            **kwargs
                Passed on to the optimizer.

            Returns
            -------
            list
                The stage's solution.
            """
            inactive = [
                name
                for name in fwi.wave.physical_parameters.select()
                if name not in functional.control_parameter_names
            ]
            before = {
                n: fwi.wave.physical_parameters[n].dat.data_ro.copy()
                for n in inactive
            }
            solution = real_minimize(functional, **kwargs)
            held.append(
                all(
                    np.array_equal(fwi.wave.physical_parameters[n].dat.data_ro, value)
                    for n, value in before.items()
                )
            )
            return solution

        monkeypatch.setitem(
            optimization.__dict__, "minimize_with_tao", observed_minimize
        )
        rho, cp, cs = fwi.run_fwi(
            adjoint_type=adjoint_type,
            adjoint_options=settings,
            stages=stages,
            maxiter=2,
            vmin=ELASTIC_VMIN,
            vmax=ELASTIC_VMAX,
        )
        monkeypatch.setitem(optimization.__dict__, "minimize_with_tao", real_minimize)
        assert all(held), "a stage moved a control it does not expose"
        assert fwi.current_iteration == iterations
        assert len(fwi.functional_history) == iterations + 1
        assert np.array_equal(
            rho.dat.data_ro, np.full_like(rho.dat.data_ro, ELASTIC_GUESS["density"])
        ), "the density moved although no stage moves it"
        histories[adjoint_type] = np.array(fwi.functional_history)
        results[adjoint_type] = (cp.dat.data_ro.copy(), cs.dat.data_ro.copy())
    np.testing.assert_allclose(histories[UFL], histories[AUTOMATED], rtol=1e-8)
    for ufl, tape in zip(results[UFL], results[AUTOMATED]):
        np.testing.assert_allclose(ufl, tape, rtol=1e-8)


@pytest.mark.newer_firedrake
@pytest.mark.parametrize("adjoint_type", [AUTOMATED, UFL], ids=["automated", "ufl"])
def test_stages_with_checkpointing_match_without(adjoint_type: AdjointType) -> None:
    """A mixed schedule does not change a staged run, for either adjoint.

    Parameters
    ----------
    adjoint_type : AdjointType
        The adjoint.
    """
    histories = []
    for settings in ({}, {"checkpointing": True, "snapshots": 5}):
        fwi = build_inversion(True)
        fwi.run_fwi(
            adjoint_type=adjoint_type,
            adjoint_options=settings,
            stages=[(Parameter.S_WAVE_VELOCITY, 2), (Parameter.P_WAVE_VELOCITY, 2)],
            vmin=ELASTIC_VMIN,
            vmax=ELASTIC_VMAX,
        )
        histories.append(np.array(fwi.functional_history))
    np.testing.assert_allclose(histories[1], histories[0], rtol=1e-10)


def test_tao_reasons_name_the_converged_reasons() -> None:
    """TAO's converged reasons are named, as ints or as petsc4py's enum.

    The reasons do not depend on the problem, so a solver that is built without
    one is enough to read them.
    """
    from petsc4py import PETSc

    from spyro.tools import optimization

    reasons = optimization.TAOSolver.__new__(optimization.TAOSolver)._tao_reasons
    gatol = PETSc.TAO.ConvergedReason.CONVERGED_GATOL
    assert reasons[gatol] == "CONVERGED_GATOL"
    assert reasons[int(gatol)] == "CONVERGED_GATOL"


def test_ufl_ensemble_on_a_released_firedrake(monkeypatch: object) -> None:
    """The UFL-derived misfit is summed over the ensemble on any Firedrake.

    A released Firedrake builds a pyadjoint ``ReducedFunctional`` from the
    first argument of ``EnsembleReducedFunctional``, which refuses a misfit
    recorded on no tape. That constructor is imitated here, so the fallback of
    ``_ensemble_reduced_functional`` runs whichever Firedrake is installed, and
    its value and derivative are checked against the automated adjoint.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces Firedrake's constructor in spyro's module.
    """
    from pyadjoint import ReducedFunctional

    from spyro.reduced_functionals import fwi as fwi_module

    reference = build_inversion(False).reduced_functional(adjoint_type=AUTOMATED)
    value = reference.value
    derivative = reference.derivative()

    class Released(fwi_module.EnsembleReducedFunctional):
        """``EnsembleReducedFunctional`` as a released Firedrake builds it.

        Parameters
        ----------
        functional : object
            The local functional, wrapped in a pyadjoint ``ReducedFunctional``.
        control : object
            Its controls.
        ensemble : firedrake.Ensemble
            The ensemble the shots are distributed over.
        **kwargs : object
            The other arguments of Firedrake's constructor.
        """

        def __init__(
            self,
            functional: object,
            control: object,
            ensemble: object,
            **kwargs: object,
        ) -> None:
            ReducedFunctional(functional, control)
            super().__init__(functional, control, ensemble, **kwargs)

    monkeypatch.setattr(fwi_module, "EnsembleReducedFunctional", Released)
    functional = build_inversion(False).reduced_functional(adjoint_type=UFL)
    assert type(functional._functional) is fwi_module._UFLEnsembleReducedFunctional
    assert functional.value == pytest.approx(value, rel=1e-12, abs=0.0)
    # Evaluated through the ensemble reduction, at the same point.
    resummed = functional(current_point(functional))
    assert resummed == pytest.approx(value, rel=1e-12, abs=0.0)
    assert relative_error(functional.derivative(), derivative) <= 1e-10


def test_spatial_shots_are_summed(tmp_path: object) -> None:
    """Several shots on one ensemble member add up, stored or recomputed.

    Under spatial parallelism every shot is a propagation of the one member,
    and the functional of the inversion is the sum of the single-shot ones.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the shot records.
    """
    sources = [(-0.1, 0.3), (-0.1, 0.7)]
    single = []
    for source in sources:
        fwi = build_inversion(False, sources=[source])
        functional = fwi.reduced_functional(adjoint_type=UFL)
        single.append((functional.value, functional.derivative()))
    for store_forward in (True, False):
        fwi = build_inversion(False, sources=sources, parallelism="spatial")
        functional = fwi.reduced_functional(
            adjoint_type=UFL, store_forward=store_forward
        )
        assert functional.value == pytest.approx(sum(v for v, _ in single), rel=1e-12)
        derivative = functional.derivative()
        expected = fire.Cofunction(derivative.function_space())
        for _, value in single:
            expected.dat.data_wo[:] += value.dat.data_ro
        assert relative_error(derivative, expected) <= 1e-12


def test_get_gradient_uses_the_ufl_derived_adjoint() -> None:
    """``get_gradient`` differentiates with the adjoint the inversion names.

    It used to call the acoustic solver's default, the hand-derived adjoint,
    whatever ``adjoint_type`` said. The UFL-derived gradient is the lumped
    mass representer of the functional's derivative.
    """
    fwi = build_inversion(False)
    fwi.adjoint_type = UFL
    gradient = fwi.get_gradient(save=False)
    assert fwi.wave.adjoint_type is UFL
    reference = build_inversion(False).reduced_functional(adjoint_type=UFL)
    derivative = reference.derivative()
    space = gradient.function_space()
    measure = fire.dx(**fwi.wave.quadrature_rule)
    lumped = fire.assemble(fire.TestFunction(space) * measure)
    represented = fire.Cofunction(space.dual())
    represented.dat.data_wo[:] = lumped.dat.data_ro * gradient.dat.data_ro
    assert relative_error(represented, derivative) <= 1e-10


def test_elastic_get_functional_under_the_ufl_derived_adjoint() -> None:
    """The functional of an elastic record integrates every component in time."""
    fwi = build_inversion(True)
    fwi.adjoint_type = UFL
    value = fwi.get_functional()
    assert np.isscalar(value)
    reference = build_inversion(True).reduced_functional(adjoint_type=UFL).value
    assert value == pytest.approx(reference, rel=1e-10)


def test_elastic_hand_derived_adjoint_is_refused() -> None:
    """An elastic inversion is pointed at the adjoints written for it."""
    fwi = build_inversion(True)
    with pytest.raises(NotImplementedError, match="UFL_DERIVED_ADJOINT"):
        fwi.run_fwi(adjoint_type=AdjointType.IMPLEMENTED_ADJOINT, maxiter=1)
    with pytest.raises(NotImplementedError, match="UFL_DERIVED_ADJOINT"):
        fwi.get_gradient()


def test_adjoint_settings_are_checked_against_the_adjoint() -> None:
    """Each adjoint takes its own settings, and refuses the other's."""
    fwi = build_inversion(False)
    with pytest.raises(ValueError, match="storage"):
        fwi.run_fwi(adjoint_type=AUTOMATED, adjoint_options={"storage": "DISK"})
    with pytest.raises(ValueError, match="gc_timestep_frequency"):
        fwi.run_fwi(adjoint_type=UFL, adjoint_options={"gc_timestep_frequency": 5})
    with pytest.raises(ValueError, match="UFL_DERIVED_ADJOINT"):
        fwi.run_fwi(
            adjoint_type=AdjointType.IMPLEMENTED_ADJOINT,
            adjoint_options={"checkpointing": True},
        )
    with pytest.raises(ValueError, match="RAM or on DISK"):
        fwi.reduced_functional(adjoint_type=UFL, checkpointing=True, storage="tape")
    with pytest.raises(ValueError, match="reduced functional"):
        fwi.reduced_functional(adjoint_type=AdjointType.IMPLEMENTED_ADJOINT)


def test_ufl_derived_adjoint_refuses_a_pml(monkeypatch: object) -> None:
    """The UFL-derived adjoint of a PML formulation is not written yet.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Presents the solver as a PML one.
    """
    fwi = build_inversion(False)
    monkeypatch.setattr(fwi.wave, "abc_type", AbsorbingBCsType.PML)
    with pytest.raises(NotImplementedError, match="PML"):
        fwi.reduced_functional(adjoint_type=UFL)


def test_source_injection_leaves_the_source_unscaled() -> None:
    """The point source is the wavelet times the same cofunction at each step.

    With a delay of zero the Ricker wavelet is exactly one at the first step,
    where UFL reduces the scaled source to the source cofunction itself. A
    buffer aliasing it was then scaled in place at every step, so the source
    injected was the running product of the wavelet, and a checkpoint replay
    from the first step found nothing left to inject. Nudging the first
    value off one must therefore change the record by a rounding error only.
    """
    records = []
    for first in (1.0, np.nextafter(1.0, 0.0)):
        wave = spyro.AcousticWave(dictionary=deepcopy(build_dictionary()))
        wave.set_mesh(input_mesh_parameters={"edge_length": 0.25})
        wave.set_initial_velocity_model(constant=ACOUSTIC_GUESS)
        wave.use_vertex_only_mesh = True
        assert wave.sources.wavelet[0] == 1.0
        wave.sources.wavelet[0] = first
        wave.forward_solve()
        records.append(np.array(wave.forward_solution_receivers))
    np.testing.assert_allclose(records[1], records[0], rtol=1e-12, atol=1e-14)
