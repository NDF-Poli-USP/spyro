"""Automated adjoint of the coupled fluid-solid wave."""

import copy

import firedrake as fire
import numpy as np
import pytest
from pyadjoint import AdjFloat

from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave
from spyro.utils.typing import (
    AdjointType,
    ElasticMaterialParameter,
    FluidMaterialParameter,
    WaveType,
)

from .test_acoustic_elastic_tti import ANISOTROPY
from .test_acoustic_elastic_viscoelastic import _gsls_fit

# Off the mesh nodes, so the comparison exercises the interpolation.
RECEIVER_LOCATIONS = [(-0.3, 0.25), (-0.17, 0.13), (-0.42, 0.38)]

# Initial model of the inversion; the observed data come from the default.
GUESS = {
    "velocity_fluid": 1.45,
    "density_solid": 2.3,
    "p_wave_velocity": 2.7,
    "s_wave_velocity": 1.5,
}
FLUID_CONTROLS = (
    FluidMaterialParameter.DENSITY,
    FluidMaterialParameter.P_WAVE_VELOCITY,
)
SOLID_CONTROLS = (
    ElasticMaterialParameter.DENSITY,
    ElasticMaterialParameter.P_WAVE_VELOCITY,
    ElasticMaterialParameter.S_WAVE_VELOCITY,
)
# The wave reflected by the solid reaches the receivers after about 0.5 s:
# the Taylor tests run past it, so the functional depends on the solid.
TAYLOR_FINAL_TIME = 0.6


def add_solid_medium(dictionary: dict, medium: str) -> dict:
    """Make the solid anisotropic, viscoelastic or both.

    Parameters
    ----------
    dictionary : dict
        Spyro model dictionary with an isotropic elastic solid.
    medium : str
        ``"iso"``, ``"vti"``, ``"tti"``, ``"visco-iso"`` or ``"visco-tti"``.

    Returns
    -------
    dict
        ``dictionary``, changed in place.
    """
    synthetic_data = dictionary["synthetic_data"]
    if medium in ("vti", "tti", "visco-tti"):
        synthetic_data.update(ANISOTROPY)
    if medium in ("tti", "visco-tti"):
        synthetic_data["theta"] = 30.0
    if medium.startswith("visco"):
        # Q = 30 for every parameter, as in the coupled viscoelastic tests.
        y, omega = _gsls_fit(2.0, 30.0, 3)
        dictionary["viscoelastic"] = True
        synthetic_data.update(
            {
                name: 1.0 / 30.0
                for name in ("Q_vp", "Q_vs", "Q_epsilon", "Q_delta", "Q_gamma")
            }
        )
        dictionary["viscoelasticity"] = {
            "visco_type": "maxwell_gsls_Q",
            "branches": len(y),
            "omega_gsls": list(omega),
            "y_gsls": list(y),
        }
    return dictionary


def make_dictionary(
    final_time: float = 0.3, use_vertex_only_mesh: bool = False
) -> dict:
    """Build a small fluid-over-solid model.

    Parameters
    ----------
    final_time : float, optional
        Final time of the forward solve.
    use_vertex_only_mesh : bool, optional
        Whether sources and receivers use vertex-only meshes, as the
        automated adjoint does.

    Returns
    -------
    dict
        Spyro model dictionary.
    """
    return {
        "options": {
            "cell_type": "Q",
            "variant": "lumped",
            "degree": 2,
            "dimension": 2,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 0.5,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
            "edge_length": 0.1,
            "interface_z": -0.5,
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.2, 0.25)],
            "frequency": 5.0,
            "delay": 0.2,
            "delay_type": "time",
            "amplitude": 1.0,
            "receiver_locations": RECEIVER_LOCATIONS,
            "use_vertex_only_mesh": use_vertex_only_mesh,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": final_time,
            "dt": 0.0005,
            "output_frequency": 100000,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
        "synthetic_data": {
            "type": "object",
            "velocity_fluid": 1.5,
            "density_fluid": 1.2,
            "density_solid": 2.5,
            "p_wave_velocity": 3.0,
            "s_wave_velocity": 1.6,
            "real_velocity_file": None,
        },
    }


def test_vertex_only_receivers_sample_the_pressure() -> None:
    """Vertex-only-mesh receivers read the pressure the forward solve records.

    The automated adjoint samples the receivers by interpolating
    :meth:`~spyro.solvers.acoustic_elastic_wave.AcousticElasticWave.receiver_field`
    onto a vertex-only mesh, so that the sampling is recorded on the tape.
    It must give the values the point evaluation of the forward solve gives.

    Returns
    -------
    None
        The test passes when both samplings of the final pressure agree.
    """
    wave = AcousticElasticWave(make_dictionary())
    assert wave.receivers.wave_type == WaveType.ISOTROPIC_ACOUSTIC
    assert wave.sources.wave_type == WaveType.ISOTROPIC_ACOUSTIC

    wave.forward_solve()
    point_evaluation = np.asarray(wave.forward_solution_receivers)[-1]
    assert np.max(np.abs(point_evaluation)) > 1e-8, "no signal at the receivers"

    interpolator = wave.receivers.receiver_interpolator(wave.receiver_field())
    sampled = fire.assemble(interpolator).dat.data_ro
    vertex_only = np.empty_like(sampled)
    vertex_only[wave.receivers.vom_input_indices] = sampled

    assert np.allclose(vertex_only, point_evaluation, rtol=1e-10, atol=1e-14)


def test_vertex_only_forward_matches_point_evaluation() -> None:
    """The coupled forward solve gives the same record on vertex-only meshes.

    With vertex-only meshes the source is a term of the fluid form and the
    receivers interpolate the pressure; otherwise the source is written into
    the right-hand side and the receivers evaluate the pressure point by
    point. Both represent the same point source and the same sampling.

    Returns
    -------
    None
        The test passes when both receiver records agree at every time step.
    """
    point_evaluation = AcousticElasticWave(make_dictionary())
    point_evaluation.forward_solve()
    expected = np.asarray(point_evaluation.forward_solution_receivers)

    vertex_only = AcousticElasticWave(make_dictionary(use_vertex_only_mesh=True))
    assert vertex_only.point_source_in_form
    vertex_only.forward_solve()
    record = np.asarray(vertex_only.forward_solution_receivers)

    assert record.shape == expected.shape
    assert np.max(np.abs(expected)) > 1e-2, "no signal at the receivers"
    assert np.allclose(
        record, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
    )


@pytest.mark.newer_firedrake
def test_gradient_solve_gives_a_field_per_control() -> None:
    """The coupled automated adjoint differentiates every material parameter.

    Returns
    -------
    None
        The test passes when ``gradient_solve`` returns one finite, nonzero
        field per selected control, on the submesh of its medium, and refuses
        the hand-implemented adjoint.
    """
    exact = AcousticElasticWave(make_dictionary(use_vertex_only_mesh=True))
    exact.forward_solve()

    dictionary = make_dictionary()
    dictionary["synthetic_data"].update(GUESS)
    wave = AcousticElasticWave(dictionary)
    wave.real_shot_record = exact.forward_solution_receivers
    wave.enable_automated_adjoint()
    wave.forward_solve()
    assert isinstance(wave.functional_value, AdjFloat)
    assert wave.functional_value > 0.0

    with pytest.raises(NotImplementedError):
        wave.gradient_solve(adjoint_type=AdjointType.IMPLEMENTED_ADJOINT)

    gradients = wave.gradient_solve()
    submesh = {
        FluidMaterialParameter: wave.submesh_fluid,
        ElasticMaterialParameter: wave.submesh_solid,
    }
    assert set(gradients) == set(FLUID_CONTROLS + SOLID_CONTROLS)
    for name, gradient in gradients.items():
        assert isinstance(gradient, fire.Function)
        assert gradient.function_space().mesh() is submesh[type(name)]
        assert np.all(np.isfinite(gradient.dat.data_ro))
        assert fire.norm(gradient) > 0.0, f"zero gradient for {name}"


def coupled_taylor_rate(dictionary: dict, control_parameters: tuple | None) -> float:
    """Run the Taylor test of the coupled automated adjoint.

    The observed data come from ``dictionary`` and the inversion starts from
    it with :data:`GUESS` replacing its material parameters.

    Parameters
    ----------
    dictionary : dict
        Spyro model dictionary of the true model.
    control_parameters : tuple or None
        Controls to differentiate with respect to; ``None`` selects every
        material parameter of both media.

    Returns
    -------
    float
        Smallest convergence rate of the Taylor remainder.
    """
    observed = copy.deepcopy(dictionary)
    observed["acquisition"]["use_vertex_only_mesh"] = True
    exact = AcousticElasticWave(observed)
    exact.forward_solve()

    guess = copy.deepcopy(dictionary)
    guess["synthetic_data"].update(GUESS)
    wave = AcousticElasticWave(guess)
    wave.real_shot_record = exact.forward_solution_receivers
    wave.enable_automated_adjoint(control_parameters=control_parameters)
    try:
        wave.forward_solve()
        # The point source enters each time step through its scalar time
        # function: no taped block outputs a source cofunction.
        assert not any(
            isinstance(output.output, fire.Cofunction)
            for block in wave.automated_adjoint._tape.get_blocks()
            for output in block.get_outputs()
        ), "the tape records a source cofunction"
        gradients = wave.gradient_solve()

        # A tenth of each control keeps the test in its asymptotic regime,
        # as in test_elastic_auto_adj_2d.py.
        rng = np.random.default_rng(42)
        directions = [
            fire.Function(
                control.function_space(),
                val=0.1 * control.dat.data_ro * rng.random(control.dat.data_ro.shape),
            )
            for control in wave.automated_adjoint.controls
        ]
        return wave.automated_adjoint.verify_gradient(
            wave.automated_adjoint.controls, direction=directions, dJdm=gradients
        )
    finally:
        wave.automated_adjoint.clear_tape()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("medium", "control_parameters"),
    [
        pytest.param("iso", None, id="iso-all-controls"),
        # The solid derivatives are orders of magnitude below the fluid ones
        # here, so an error in them would not show when testing all controls.
        # Anisotropy and attenuation only change the solid, so the other
        # media are tested on the solid controls.
        pytest.param("iso", SOLID_CONTROLS, id="iso-solid-controls"),
        pytest.param("vti", SOLID_CONTROLS, id="vti-solid-controls"),
        pytest.param("tti", SOLID_CONTROLS, id="tti-solid-controls"),
        pytest.param("visco-iso", SOLID_CONTROLS, id="visco-iso-solid-controls"),
        pytest.param("visco-tti", SOLID_CONTROLS, id="visco-tti-solid-controls"),
    ],
)
def test_coupled_taylor(medium: str, control_parameters: tuple | None) -> None:
    """Taylor-test the coupled automated adjoint.

    Parameters
    ----------
    medium : str
        Solid medium, as :func:`add_solid_medium` takes it.
    control_parameters : tuple or None
        Controls to differentiate with respect to; ``None`` selects every
        material parameter of both media.

    Returns
    -------
    None
        The test passes when the Taylor remainder converges at second order.
    """
    rate = coupled_taylor_rate(
        add_solid_medium(make_dictionary(final_time=TAYLOR_FINAL_TIME), medium),
        control_parameters,
    )
    assert rate > 1.9, f"Taylor convergence rate {rate:.4f} < 1.90"
