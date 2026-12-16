"""Quadratic damping layer of the acoustic solver without PML.

The layer occupies the outer ``pad_length`` of the mesh on the bottom and the
sides; it is zero inside and absorbs what reaches the pad. The test compares
it with reflecting (rigid) sides and bottom, where the late traces carry
everything that comes back. Against the first-order non-reflecting condition
alone the comparison would not hold in this small box: at near-normal
incidence that condition reflects almost nothing, while a layer thinner than
a wavelength reflects a few percent from its own gradient.
"""

import numpy as np
import pytest

import spyro
from spyro.solvers.damping_layer import damping_profile

PAD = 0.25


def build_wave(
    damping: bool, reference_velocity: float | None = None
) -> spyro.AcousticWave:
    """Small constant-velocity problem with rigid sides and bottom.

    Parameters
    ----------
    damping : bool
        Add the damping layer.
    reference_velocity : float, optional
        Velocity that sets the strength of the layer, instead of the largest
        velocity of the model.

    Returns
    -------
    spyro.AcousticWave
        Wave with mesh and velocity set.
    """
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 2,
                    "dimension": 2},
        "parallelism": {"type": "automatic"},
        "mesh": {"length_z": 1.0, "length_x": 1.0, "length_y": 0.0,
                 "mesh_file": None, "mesh_type": "firedrake_mesh"},
        "acquisition": {"source_type": "ricker",
                        "source_locations": [(-0.1, 0.5)],
                        "frequency": 5.0, "delay": 1.5,
                        "delay_type": "multiples_of_minimum",
                        "receiver_locations": spyro.create_transect(
                            (-0.2, 0.3), (-0.2, 0.7), 5)},
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
            "absorb_bottom": False,
            "absorb_right": False,
            "absorb_left": False,
            "damping_layer": (
                {
                    "pad_length": PAD,
                    "reflection": 1e-3,
                    "reference_velocity": reference_velocity,
                }
                if damping
                else None
            ),
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 1.5,
            "dt": 0.002,
            "amplitude": 1,
            "output_frequency": 10**9,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "forward_output_filename": None,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "gradient_output": False,
            "gradient_filename": None,
            "adjoint_output": False,
            "adjoint_filename": None,
            "debug_output": False,
        },
    }
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.05})
    wave.set_initial_velocity_model(constant=1.5)
    return wave


def test_damping_profile_is_zero_inside_and_grows_into_the_pad() -> None:
    """The coefficient vanishes in the interior and reaches its maximum at
    the outer boundary."""
    wave = build_wave(damping=True)
    wave.forward_solve()
    gamma = damping_profile(wave).dat.data_ro
    gamma_max = 3.0 * 1.5 * np.log(1e3) / (2.0 * PAD)
    assert gamma.min() == pytest.approx(0.0)
    assert gamma.max() == pytest.approx(gamma_max, rel=1e-6)
    assert np.count_nonzero(gamma) < gamma.size


def test_damping_reference_velocity_fixes_the_layer() -> None:
    """A reference velocity, not the model's largest one, sets the layer."""
    wave = build_wave(damping=True, reference_velocity=3.0)
    wave.forward_solve()
    gamma = damping_profile(wave).dat.data_ro
    assert gamma.max() == pytest.approx(3.0 * 3.0 * np.log(1e3) / (2.0 * PAD), rel=1e-6)
    # The same layer whatever the velocity of the model.
    wave.set_initial_velocity_model(constant=2.5)
    wave.forward_solve()
    assert np.array_equal(damping_profile(wave).dat.data_ro, gamma)
    with pytest.raises(ValueError, match="reference_velocity"):
        build_wave(damping=True, reference_velocity=0.0)


def test_damping_layer_absorbs_late_arrivals() -> None:
    """Early traces are unchanged; late traces, made of waves returning from
    the rigid boundaries, lose most of their energy."""
    plain = build_wave(damping=False)
    plain.forward_solve()
    damped = build_wave(damping=True)
    damped.forward_solve()
    a = plain.forward_solution_receivers
    b = damped.forward_solution_receivers
    steps = a.shape[0]
    # Up to 0.15 s nothing has gone to the layer and back to the receivers.
    early = slice(0, steps // 10)
    late = slice(steps // 2, steps)
    assert np.abs(a[early] - b[early]).max() < 1e-3 * np.abs(a).max()
    assert np.sum(b[late] ** 2) < 0.3 * np.sum(a[late] ** 2)
