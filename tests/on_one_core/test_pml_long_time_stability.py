"""Long-time stability of the acoustic PML on KMV triangles of degree 4."""

import firedrake as fire
import numpy as np
import pytest

import spyro


def run_layered_pml(
    abc_options: dict, final_time: float = 2.5
) -> spyro.examples.Rectangle_acoustic:
    """Run the layered PML problem of ``test_plot``.

    Parameters
    ----------
    abc_options : dict
        Entries added to the absorbing boundary dictionary, such as ``pml_type``
        and ``pml_alpha``. Empty to use the defaults.
    final_time : float, optional
        Final time of the run in seconds. Default is 2.5.

    Returns
    -------
    spyro.examples.Rectangle_acoustic
        The wave after its forward solve.
    """
    dictionary = {}
    dictionary["mesh"] = {"length_z": 0.75, "length_x": 1.5, "h": 0.05}
    dictionary["acquisition"] = {
        "source_locations": [(-0.1, 0.75)],
        "receiver_locations": spyro.create_transect((-0.10, 0.1), (-0.10, 1.4), 10),
        "frequency": 8.0,
    }
    dictionary["time_axis"] = {"final_time": final_time, "dt": 0.0005}
    dictionary["absorving_boundary_conditions"] = dict(abc_options)
    wave = spyro.examples.Rectangle_acoustic(dictionary=dictionary)
    wave.multiple_layer_velocity_model([-0.5], [1.5, 3.0])
    wave.forward_solve()
    return wave


@pytest.mark.parametrize(
    "abc_options, bound",
    [
        ({}, 1e-3),
        ({"pml_type": "standard"}, 1e-3),
        ({"pml_type": "frequency_shifted"}, 2e-3),
    ],
    ids=["default", "standard", "frequency_shifted"],
)
def test_pml_kmv_degree_4_triangles_decays(abc_options: dict, bound: float) -> None:
    """The PML decays after the wave has left the domain.

    With the coupling of the auxiliary field written as ``-div(c**2 pp) v / c**2``,
    this run grows exponentially and exceeds the norm check of the time loop before
    1.5 s with the stiffness rule of KMV triangles (before 2 s with the mass rule).
    With the coupling integrated by parts, the field peaks at about 2.5e-2 and
    decays to about 8e-4 by 2.5 s. The frequency-shifted PML (default ``alpha`` of
    ``pi`` times 8 Hz) reflects some low-frequency energy and decays more slowly,
    to about 1.4e-3 by 2.5 s (4e-4 by 4 s).

    Parameters
    ----------
    abc_options : dict
        PML formulation entries of the dictionary; empty for the default.
    bound : float
        Upper bound of the norm of the pressure at 2.5 s.
    """
    wave = run_layered_pml(abc_options)

    assert fire.norm(wave.get_function()) < bound


def test_frequency_shifted_pml_type_reaches_the_solver() -> None:
    """``pml_type: "frequency_shifted"`` shifts the auxiliary damping by ``pml_alpha``.

    With ``pml_alpha`` equal to 0 the receiver data are those of the standard PML;
    with the default shift (``pi`` times the source frequency) they differ once
    waves have come back from the layer.
    """
    standard = run_layered_pml({"pml_type": "standard"}, final_time=1.2)
    no_shift = run_layered_pml(
        {"pml_type": "frequency_shifted", "pml_alpha": 0.0}, final_time=1.2
    )
    shifted = run_layered_pml({"pml_type": "frequency_shifted"}, final_time=1.2)

    data = np.asarray(standard.forward_solution_receivers)
    no_shift_data = np.asarray(no_shift.forward_solution_receivers)
    shifted_data = np.asarray(shifted.forward_solution_receivers)
    assert np.array_equal(data, no_shift_data)
    assert np.max(np.abs(shifted_data - data)) > 1e-6 * np.max(np.abs(data))
