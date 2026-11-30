"""Checkpointed reverse sweeps of the UFL-derived adjoint, without a tape.

The checkpoint manager executes a :mod:`checkpoint_schedules` schedule on a
second-order trajectory: it keeps only the restart pairs the schedule asks
for and recomputes the forward in between. Two levels are tested here:

* the contract of the manager, on a small trajectory of plain arrays, for
  every schedule family: each reverse step sees exactly the three states the
  first forward produced, and the forward is advanced as often as the
  schedule says;
* the UFL-derived adjoint of spyro's acoustic and elastic waves, whose
  checkpointed gradient must match the one computed from every stored state.

The second level runs on one or more spatial ranks (``mpiexec -n 2 pytest``).
"""

from copy import deepcopy

import checkpoint_schedules as cs
import firedrake as fire
import numpy as np
import pytest

import spyro
from spyro.domains.quadrature import quadrature_rules
from spyro.solvers.backward_time_integration import backward_wave_propagator
from spyro.solvers.checkpointing import checkpoint_schedule, run_reverse
from spyro.utils.typing import AdjointType, RieszMapType

UFL = AdjointType.UFL_DERIVED_ADJOINT


class Oscillator:
    """Damped oscillator with a vector state and an auxiliary component.

    Parameters
    ----------
    n : int
        Number of steps.
    """

    def __init__(self, n: int) -> None:
        self.nsteps = n
        self.previous = (np.linspace(0.01, 0.1, 37), np.ones(13))
        self.current = (np.linspace(0.03, 0.2, 37), np.ones(13) * 0.99)
        self.n = 0

    def capture(self) -> tuple:
        """Copy the previous and current states.

        Returns
        -------
        tuple
            Independent copies of both states.
        """
        return tuple(
            tuple(a.copy() for a in s) for s in (self.previous, self.current)
        )

    def restore(self, n: int, pair: tuple) -> None:
        """Restart the trajectory before step ``n``.

        Parameters
        ----------
        n : int
            Next step.
        pair : tuple
            Previous and current states.
        """
        self.n = n
        self.previous, self.current = tuple(
            tuple(a.copy() for a in s) for s in pair
        )

    def advance(self, n: int) -> None:
        """Advance one step.

        Parameters
        ----------
        n : int
            Step, which must be the next one.
        """
        assert n == self.n
        nxt = tuple(
            1.97 * b - 0.98 * a + np.sin(n * 0.1) * 0.003
            for a, b in zip(self.previous, self.current)
        )
        self.previous, self.current = self.current, nxt
        self.n += 1


def contract_schedule(kind: str, n: int, s: int) -> cs.CheckpointSchedule:
    """Return a schedule of one family.

    Parameters
    ----------
    kind : str
        Schedule family.
    n : int
        Number of steps.
    s : int
        Number of checkpoints.

    Returns
    -------
    checkpoint_schedules.CheckpointSchedule
        A fresh schedule.
    """
    if kind == "all":
        return cs.SingleMemoryStorageSchedule()
    if kind == "revolve":
        return cs.Revolve(n, s)
    if kind == "multistage":
        return cs.MultistageCheckpointSchedule(n, s, 0)
    if kind == "multistage_disk":
        return cs.MultistageCheckpointSchedule(n, s, 2)
    if kind == "hrevolve":
        return cs.HRevolve(n, s, 2)
    storage = cs.StorageType.RAM if kind == "mixed_ram" else cs.StorageType.DISK
    return cs.MixedCheckpointSchedule(n, s, storage=storage)


@pytest.mark.parametrize("n", [50, 101])
@pytest.mark.parametrize("s", [1, 2, 5])
@pytest.mark.parametrize(
    "kind",
    [
        "all",
        "revolve",
        "multistage",
        "multistage_disk",
        "hrevolve",
        "mixed_ram",
        "mixed_disk",
    ],
)
def test_schedule_contract(n: int, s: int, kind: str, tmp_path: object) -> None:
    """Every reverse step sees the states of the first forward, once.

    Parameters
    ----------
    n : int
        Number of steps.
    s : int
        Number of checkpoints.
    kind : str
        Schedule family.
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    original = Oscillator(n)
    reference = []
    for i in range(n):
        old, cur = original.capture()
        original.advance(i)
        reference.append((original.capture()[1], cur, old))
    seen = []

    def reverse(i: int, *states: tuple) -> None:
        """Compare the three states of reverse step ``i`` with the forward.

        Parameters
        ----------
        i : int
            Reverse step.
        *states : tuple
            States after, before and one step before the step.
        """
        seen.append(i)
        for state, expected in zip(states, reference[i]):
            for a, b in zip(state, expected):
                np.testing.assert_array_equal(a, b)

    manager = run_reverse(
        Oscillator(n), contract_schedule(kind, n, s), reverse, tmp_path
    )
    assert seen == list(range(n - 1, -1, -1))
    assert manager.forward_steps == manager.predicted_forward_steps
    assert manager.recomputed_steps == manager.forward_steps - n
    if kind != "all":
        assert manager.peak_ram_checkpoints <= s
    assert not list(tmp_path.iterdir())


def test_single_memory_shares_consecutive_states() -> None:
    """Storing every step holds each state once, as a list of states would.

    Step ``n + 1``'s previous state is step ``n``'s current one, so the two
    pairs share that array rather than each holding a copy: the ``n`` states
    the forward computes and the two it starts from, instead of ``2 n + 1``.
    """
    n = 40
    manager = run_reverse(
        Oscillator(n), cs.SingleMemoryStorageSchedule(), lambda *args: None
    )
    state_bytes = sum(a.nbytes for a in Oscillator(n).capture()[0])
    assert manager.peak_saved_bytes == (n + 2) * state_bytes


@pytest.mark.parametrize(
    "snapshots, storage, expected",
    [
        (None, cs.StorageType.RAM, cs.SingleMemoryStorageSchedule),
        (5, cs.StorageType.RAM, cs.MixedCheckpointSchedule),
        (5, cs.StorageType.DISK, cs.MixedCheckpointSchedule),
        # More snapshots than steps are clipped to what the steps can hold.
        (500, cs.StorageType.RAM, cs.MixedCheckpointSchedule),
    ],
)
def test_checkpoint_schedule_rule(
    snapshots: int | None, storage: cs.StorageType, expected: type
) -> None:
    """``snapshots`` chooses the schedule the same way for both adjoints.

    Parameters
    ----------
    snapshots : int or None
        Number of checkpoints, or ``None`` to keep every step.
    storage : checkpoint_schedules.StorageType
        Where the checkpoints are kept.
    expected : type
        Schedule class the rule must give.
    """
    schedule = checkpoint_schedule(101, snapshots, storage)
    assert isinstance(schedule, expected)


def test_checkpoint_schedule_rejects_other_storage() -> None:
    """Checkpoints are kept in RAM or on disk, nowhere else."""
    with pytest.raises(ValueError, match="RAM or on DISK"):
        checkpoint_schedule(101, 5, cs.StorageType.WORK)


def acoustic_dictionary() -> dict:
    """Return a one-source acoustic configuration of 101 time steps.

    Returns
    -------
    dict
        Model dictionary.
    """
    return {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 2,
            "dimension": 2,
        },
        "parallelism": {"type": "spatial"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.1, 0.5)],
            "frequency": 5.0,
            "delay": 0.0,
            "delay_type": "time",
            "receiver_locations": [(-0.3, 0.25), (-0.3, 0.5), (-0.3, 0.75)],
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.2,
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


def elastic_dictionary(material: dict) -> dict:
    """Return the same configuration for an isotropic elastic medium.

    Parameters
    ----------
    material : dict
        Density and the two wave speeds.

    Returns
    -------
    dict
        Model dictionary.
    """
    dictionary = acoustic_dictionary()
    dictionary["acquisition"]["amplitude"] = np.array([0.0, 1.0])
    dictionary["time_axis"].pop("amplitude")
    dictionary["synthetic_data"] = {
        "type": "object",
        **material,
        "real_velocity_file": None,
    }
    return dictionary


GUESS = {"density": 2.0, "p_wave_velocity": 2.5, "s_wave_velocity": 1.2}
TRUE = {"density": 2.2, "p_wave_velocity": 3.0, "s_wave_velocity": 1.5}


def build_wave(elastic: bool, material: dict, mesh: object) -> object:
    """Build a wave on the test mesh, with its model set.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    material : dict
        Density and the two wave speeds; an acoustic wave reads the p-wave
        velocity.
    mesh : firedrake.MeshGeometry
        Mesh, shared so that replay and reference have the same partition.

    Returns
    -------
    Wave
        Wave ready for its forward solve.
    """
    if elastic:
        wave = spyro.IsotropicWave(dictionary=elastic_dictionary(material))
    else:
        wave = spyro.AcousticWave(dictionary=acoustic_dictionary())
    wave.set_mesh(user_mesh=mesh, input_mesh_parameters={})
    if not elastic:
        wave.set_initial_velocity_model(constant=material["p_wave_velocity"])
    return wave


@pytest.fixture(scope="module", params=[False, True], ids=["acoustic", "elastic"])
def observed(request: object) -> tuple:
    """Return the mesh and the record of the true model.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Whether the medium is elastic.

    Returns
    -------
    tuple
        ``(elastic, mesh, record)``.
    """
    elastic = request.param
    # Built on COMM_WORLD rather than on a wave's ensemble, whose
    # communicator is freed with the wave: every wave of the module shares it.
    mesh = spyro.rectangle_mesh(8, 8, 1.0, 1.0, comm=fire.COMM_WORLD)
    wave = build_wave(elastic, TRUE, mesh)
    wave.use_vertex_only_mesh = True
    wave.forward_solve()
    return elastic, wave.mesh, np.array(wave.forward_solution_receivers)


def ufl_gradient(
    observed: tuple,
    schedule: object | None = None,
    riesz_map: RieszMapType = RieszMapType.L2,
    scratch: str | None = None,
) -> tuple:
    """Run the guess forward, then the UFL-derived reverse sweep.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    schedule : checkpoint_schedules.CheckpointSchedule or callable, optional
        Checkpoint schedule, or ``None`` to store every state.
    riesz_map : RieszMapType, optional
        Gradient (``L2``) or derivative (``l2``).
    scratch : str, optional
        Parent of disk checkpoints.

    Returns
    -------
    tuple
        ``(wave, functional, record, gradients)``, with one gradient per
        control keyed by parameter.
    """
    elastic, mesh, record = observed
    wave = build_wave(elastic, GUESS, mesh=mesh)
    wave.enable_implemented_adjoint(adjoint_type=UFL)
    wave.real_shot_record = record
    if schedule is not None:
        wave.enable_checkpointing(schedule, scratch=scratch)
    wave.forward_solve()
    functional = wave.functional_value
    receivers = np.array(wave.forward_solution_receivers)
    gradient = backward_wave_propagator(wave, adjoint_type=UFL, riesz_map=riesz_map)
    gradients = dict(gradient.items()) if elastic else {"c": gradient}
    return wave, functional, receivers, gradients


def relative_error(actual: object, expected: object, comm: object) -> float:
    """Return the relative l2 error of the owned coefficients.

    Parameters
    ----------
    actual, expected : firedrake.Function or firedrake.Cofunction
        Fields on the same partition.
    comm : mpi4py.MPI.Comm
        Communicator of the partition.

    Returns
    -------
    float
        ``|actual - expected| / |expected|``.
    """
    a = actual.dat.data_ro
    b = expected.dat.data_ro
    difference = comm.allreduce(float(np.vdot(a - b, a - b)))
    reference = comm.allreduce(float(np.vdot(b, b)))
    return float(np.sqrt(difference / reference))


@pytest.fixture(scope="module")
def full_storage(observed: tuple) -> dict:
    """Return the reference sweeps, from every stored forward state.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.

    Returns
    -------
    dict
        Reference ``(functional, record, gradients)`` per Riesz map.
    """
    return {
        riesz_map: ufl_gradient(observed, riesz_map=riesz_map)[1:]
        for riesz_map in (RieszMapType.L2, RieszMapType.l2)
    }


@pytest.mark.parametrize(
    "snapshots, storage",
    [
        (None, cs.StorageType.RAM),
        (2, cs.StorageType.RAM),
        (5, cs.StorageType.RAM),
        (20, cs.StorageType.RAM),
        (5, cs.StorageType.DISK),
    ],
)
@pytest.mark.parametrize("riesz_map", [RieszMapType.L2, RieszMapType.l2])
def test_checkpointed_gradient_matches_full_storage(
    observed: tuple,
    full_storage: dict,
    snapshots: int | None,
    storage: cs.StorageType,
    riesz_map: RieszMapType,
    tmp_path: object,
) -> None:
    """Replay reproduces the functional and every control's gradient.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    full_storage : dict
        Reference sweeps.
    snapshots : int or None
        Checkpoints of the mixed schedule, or ``None`` to keep every step.
    storage : checkpoint_schedules.StorageType
        Where the checkpoints are kept.
    riesz_map : RieszMapType
        Gradient or derivative.
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    comm = observed[1].comm
    scratch = comm.bcast(str(tmp_path), root=0)
    wave, functional, receivers, gradients = ufl_gradient(
        observed,
        schedule=lambda steps: checkpoint_schedule(steps, snapshots, storage),
        riesz_map=riesz_map,
        scratch=scratch,
    )
    expected_functional, expected_receivers, expected = full_storage[riesz_map]

    if comm.size == 1:
        np.testing.assert_array_equal(receivers, expected_receivers)
        assert functional == expected_functional
    else:
        difference = np.linalg.norm(receivers - expected_receivers)
        assert difference <= 1e-14 * np.linalg.norm(expected_receivers)
        assert functional == pytest.approx(expected_functional, rel=1e-12)
    assert wave.forward_solution is None, "replay must not store the states"
    assert set(gradients) == set(expected)
    for key, value in expected.items():
        assert type(gradients[key]) is type(value)
        assert relative_error(gradients[key], value, comm) <= 1e-12, key

    manager = wave.checkpoint_manager
    assert manager.closed
    assert manager.forward_steps == manager.predicted_forward_steps
    assert manager.recomputed_steps == manager.forward_steps - len(wave.misfit)
    if snapshots is not None:
        assert manager.recomputed_steps > 0
        if storage is cs.StorageType.RAM:
            assert manager.peak_ram_checkpoints <= snapshots
        else:
            assert manager.peak_disk_checkpoints > 0
    else:
        assert manager.recomputed_steps == 0
    comm.barrier()
    assert not list(tmp_path.iterdir()), "disk checkpoints were left behind"


def test_derivative_is_lumped_mass_times_gradient(full_storage: dict) -> None:
    """The ``l2`` derivative is the ``L2`` gradient times the lumped mass.

    The gradient is the representer of the derivative in the mass matrix
    assembled with the solver's quadrature, which is diagonal for these
    elements, so the two must agree to rounding.

    Parameters
    ----------
    full_storage : dict
        Reference sweeps.
    """
    gradients = full_storage[RieszMapType.L2][2]
    derivatives = full_storage[RieszMapType.l2][2]
    for key, gradient in gradients.items():
        space = gradient.function_space()
        quadrature, _, _ = quadrature_rules(space)
        mass = fire.assemble(fire.TestFunction(space) * fire.dx(**quadrature))
        lumped = fire.Cofunction(space.dual())
        lumped.dat.data_wo[:] = mass.dat.data_ro * gradient.dat.data_ro
        comm = space.mesh().comm
        assert relative_error(lumped, derivatives[key], comm) <= 1e-10, key


def test_checkpointed_mixed_taylor(observed: tuple) -> None:
    """A gradient replayed from a mixed schedule has a second-order remainder.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    """
    elastic = observed[0]

    def schedule(steps: int) -> cs.CheckpointSchedule:
        """Return a mixed schedule of two checkpoints.

        Parameters
        ----------
        steps : int
            Number of steps.

        Returns
        -------
        checkpoint_schedules.CheckpointSchedule
            The schedule.
        """
        return checkpoint_schedule(steps, 2)

    wave, functional, _, gradients = ufl_gradient(
        observed, schedule=schedule, riesz_map=RieszMapType.l2
    )
    parameter = (
        spyro.ElasticMaterialParameter.S_WAVE_VELOCITY
        if elastic
        else spyro.AcousticMaterialParameter.P_WAVE_VELOCITY
    )
    derivative = gradients[parameter] if elastic else gradients["c"]
    control = wave.physical_parameters[parameter]
    base = control.copy(deepcopy=True)
    direction = fire.Function(control.function_space())
    rng = np.random.default_rng(3)
    direction.dat.data_wo[:] = 0.05 * rng.random(direction.dat.data_ro.shape)
    slope = fire.assemble(fire.action(derivative, direction))
    remainders = []
    for eps in [0.2, 0.1, 0.05, 0.025]:
        control.assign(base + eps * direction)
        wave.forward_solve()
        remainders.append(abs(wave.functional_value - functional - eps * slope))
    control.assign(base)
    rates = np.log2(np.array(remainders[:-1]) / remainders[1:])
    assert rates.min() >= 1.9, (rates, remainders)


def test_replay_contract_on_the_wave(observed: tuple, tmp_path: object) -> None:
    """Each reverse step of the wave's replay sees the first forward's states.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    elastic, mesh, record = observed
    wave = build_wave(elastic, GUESS, mesh=mesh)
    wave.enable_implemented_adjoint(adjoint_type=UFL)
    wave.real_shot_record = record
    states = []

    def observe(n: int, state: object) -> None:
        """Keep the state after step ``n`` of the first forward.

        Parameters
        ----------
        n : int
            Forward step.
        state : firedrake.Function
            State after the step.
        """
        assert n == len(states)
        states.append(state.dat.data_ro.copy())

    scratch = mesh.comm.bcast(str(tmp_path), root=0)
    wave.enable_checkpointing(
        lambda steps: checkpoint_schedule(steps, 5, cs.StorageType.DISK),
        scratch=scratch,
        observer=observe,
    )
    wave.forward_solve()
    nsteps = len(states)
    visited = []

    def check(n: int, np1: tuple, current: tuple, previous: tuple) -> None:
        """Compare one leapfrog stencil with the observed states.

        Parameters
        ----------
        n : int
            Reverse step.
        np1, current, previous : tuple
            States after, before and one step before the step.
        """
        visited.append(n)
        for index, actual in zip((n, n - 1, n - 2), (np1, current, previous)):
            expected = states[index] if index >= 0 else np.zeros_like(states[0])
            np.testing.assert_array_equal(actual[0], expected)

    wave.checkpoint_manager.run_reverse(check)
    assert visited == list(range(nsteps - 1, -1, -1))
    mesh.comm.barrier()
    assert not list(tmp_path.iterdir())


def test_reverse_step_count_uses_the_record(observed: tuple) -> None:
    """A rounded final time must not drop a recorded reverse step.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    """
    from spyro.solvers.ufl_adjoint_stepper import UFLAdjointStepper

    elastic, mesh, record = observed
    wave = build_wave(elastic, GUESS, mesh=mesh)
    wave.enable_implemented_adjoint(adjoint_type=UFL)
    wave.real_shot_record = record
    wave.forward_solve()
    recorded = len(wave.misfit)
    wave.current_time = np.nextafter(wave.current_time, -np.inf)
    assert int(wave.current_time / wave.dt) + 1 < recorded
    assert UFLAdjointStepper(wave).nt == recorded


def test_replay_needs_the_ufl_derived_adjoint() -> None:
    """The hand-derived adjoint cannot replay checkpoints, nor give ``l2``."""
    mesh = spyro.rectangle_mesh(2, 2, 1.0, 1.0, comm=fire.COMM_WORLD)
    wave = build_wave(False, deepcopy(GUESS), mesh)
    with pytest.raises(NotImplementedError, match="l2"):
        backward_wave_propagator(
            wave,
            adjoint_type=AdjointType.IMPLEMENTED_ADJOINT,
            riesz_map=RieszMapType.l2,
        )
    with pytest.raises(ValueError, match="UFL-derived"):
        backward_wave_propagator(
            wave,
            adjoint_type=AdjointType.IMPLEMENTED_ADJOINT,
            checkpoint_manager=object(),
        )


def test_replayed_adjoint_only_sweep_matches_stored(observed: tuple) -> None:
    """Without a gradient, replay hands every step the stored-path adjoint.

    The adjoint of each step, as ``step_callback`` sees it, is the same
    whether the forward was stored or is replayed from a mixed schedule, and
    an adjoint-only sweep returns nothing.

    Parameters
    ----------
    observed : tuple
        ``(elastic, mesh, record)`` of the true model.
    """
    adjoints = []
    for schedule in (None, lambda steps: checkpoint_schedule(steps, 3)):
        elastic, mesh, record = observed
        wave = build_wave(elastic, GUESS, mesh=mesh)
        wave.enable_implemented_adjoint(adjoint_type=UFL)
        wave.real_shot_record = record
        wave.enable_checkpointing(schedule)
        wave.forward_solve()
        seen = {}

        def keep(step: int, adjoint: object, seen: dict = seen) -> None:
            """Copy the adjoint of one step.

            Parameters
            ----------
            step : int
                Reverse step.
            adjoint : firedrake.Function
                Its adjoint state.
            seen : dict
                Where the copies are kept.
            """
            seen[step] = adjoint.dat.data_ro.copy()

        result = backward_wave_propagator(
            wave, adjoint_type=UFL, step_callback=keep, compute_gradient=False
        )
        assert result is None
        adjoints.append(seen)
    stored, replayed = adjoints
    assert sorted(replayed) == sorted(stored)
    scale = max(np.abs(value).max() for value in stored.values())
    for step, value in stored.items():
        assert np.abs(replayed[step] - value).max() <= 1e-12 * scale, step
