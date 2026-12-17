"""Local absorbing boundaries of the coupled fluid-solid wave.

A plane pressure pulse (derivative of a Gaussian) in the fluid crosses the
interface and leaves the domain through the bottom of the solid, while its
reflection leaves through the top of the fluid. With the absorbing boundaries
on (first order in the fluid, Stacey in the solid) almost no energy is left
once both have reached the boundaries; with them off, the closed column keeps
it.
"""

import firedrake as fire
import numpy as np
import pytest

from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave

pytestmark = pytest.mark.newer_firedrake

VELOCITY_FLUID = 1.5
S_WAVE_VELOCITY = 1.5
# A vanishing first Lame parameter leaves no lateral stress in a plane P
# wave, so the sides of the narrow column do not disturb it.
P_WAVE_VELOCITY = np.sqrt(2.0) * S_WAVE_VELOCITY
PULSE_CENTER = -0.25
PULSE_WIDTH = 0.04
FINAL_TIME = 0.6


def make_dictionary(absorbing: bool, anisotropic: bool) -> dict:
    """Build a narrow fluid-over-solid column for a plane wave.

    The fluid fills ``-0.5 < z < 0`` and the solid ``-1 < z < -0.5``. The
    point source is switched off: the wave comes from the initial pressure.

    Parameters
    ----------
    absorbing : bool
        Whether the local absorbing boundaries are on, the top included.
    anisotropic : bool
        Whether the solid is VTI (vanishing Thomsen parameters, so the same
        medium as the isotropic one, built through the anisotropic form).

    Returns
    -------
    dict
        Spyro model dictionary.
    """
    synthetic_data = {
        "type": "object",
        "velocity_fluid": VELOCITY_FLUID,
        "density_fluid": 1.0,
        "density_solid": 1.0,
        "p_wave_velocity": P_WAVE_VELOCITY,
        "s_wave_velocity": S_WAVE_VELOCITY,
        "real_velocity_file": None,
    }
    if anisotropic:
        synthetic_data.update(
            {"epsilon": 0.0, "delta": 0.0, "gamma": 0.0, "anisotropy_type": "exact"}
        )
    return {
        "options": {"cell_type": "Q", "variant": "lumped", "degree": 2, "dimension": 2},
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 0.1,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
            "edge_length": 0.02,
            "interface_z": -0.5,
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(PULSE_CENTER, 0.05)],
            "frequency": 5.0,
            "delay": 0.2,
            "delay_type": "time",
            "amplitude": 0.0,
            "receiver_locations": [(-0.3, 0.05)],
        },
        "absorving_boundary_conditions": {
            "status": absorbing,
            "absorb_top": True,
            "absorb_bottom": True,
            "absorb_left": True,
            "absorb_right": True,
            "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": FINAL_TIME,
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
        "synthetic_data": synthetic_data,
    }


def remaining_energy(absorbing: bool, anisotropic: bool) -> tuple[float, float]:
    """Propagate the pulse and measure the field left in the column.

    Parameters
    ----------
    absorbing : bool
        Whether the local absorbing boundaries are on.
    anisotropic : bool
        Whether the solid is built as VTI.

    Returns
    -------
    initial : float
        Squared L2 norm of the initial pressure.
    final : float
        Squared L2 norm of the final pressure plus that of the final solid
        particle velocity scaled to stress units by the solid impedance.
    """
    wave = AcousticElasticWave(make_dictionary(absorbing, anisotropic))
    wave._initialize_model_parameters()
    wave.matrix_building()

    # The derivative of a Gaussian, travelling down: one step earlier its
    # centre was one step higher up. It has no mean, as a Ricker wavelet:
    # a first-order absorbing boundary does not remove a constant pressure.
    z = fire.SpatialCoordinate(wave.submesh_fluid)[0]

    def pulse(center: float):
        s = (z - center) / PULSE_WIDTH
        return -s * fire.exp(-(s**2))

    wave.X_n.sub(0).interpolate(pulse(PULSE_CENTER))
    wave.X_nm1.sub(0).interpolate(pulse(PULSE_CENTER + VELOCITY_FLUID * wave.dt))
    initial = fire.assemble(wave.X_n.sub(0) ** 2 * fire.dx(domain=wave.submesh_fluid))
    wave.wave_propagator()

    pressure, displacement = wave.X_n.subfunctions
    previous_displacement = wave.X_nm1.subfunctions[1]
    # The pulse leaves a rigid shift of the solid behind, so the solid is
    # measured by its particle velocity, in stress units: a plane P wave's
    # stress is rho_s v_p (= v_p here) times its particle velocity.
    velocity = (displacement - previous_displacement) / wave.dt
    final = fire.assemble(pressure**2 * fire.dx(domain=wave.submesh_fluid))
    final += fire.assemble(
        P_WAVE_VELOCITY**2
        * fire.inner(velocity, velocity)
        * fire.dx(domain=wave.submesh_solid)
    )
    return float(initial), float(final)


@pytest.mark.parametrize("anisotropic", [False, True], ids=["isotropic", "vti"])
def test_coupled_absorbing_boundaries(anisotropic: bool) -> None:
    """The absorbing boundaries remove the pulse that the closed column keeps.

    Parameters
    ----------
    anisotropic : bool
        Whether the solid is built through the anisotropic (VTI) form.

    Returns
    -------
    None
        The test passes when, at the final time, the absorbing column keeps
        under 1% of the initial energy and under 5% of what the closed
        column keeps.
    """
    initial, closed = remaining_energy(absorbing=False, anisotropic=anisotropic)
    _, absorbing = remaining_energy(absorbing=True, anisotropic=anisotropic)
    assert absorbing < 0.01 * initial
    assert absorbing < 0.05 * closed
