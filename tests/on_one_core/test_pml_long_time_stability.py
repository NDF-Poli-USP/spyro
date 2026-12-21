"""Long-time stability of the acoustic PML on KMV triangles of degree 4."""

import firedrake as fire

import spyro


def test_pml_kmv_degree_4_triangles_decays() -> None:
    """The PML run decays after the wave has left the domain.

    With the coupling of the auxiliary field written as ``-div(c**2 pp) v / c**2``,
    this run grows exponentially and exceeds the norm check of the time loop before
    1.5 s with the stiffness rule of KMV triangles (before 2 s with the mass rule).
    With the coupling integrated by parts, the field peaks at about 2.5e-2 and
    decays to below 1e-3 by 2.5 s.
    """
    dictionary = {}
    dictionary["mesh"] = {"length_z": 0.75, "length_x": 1.5, "h": 0.05}
    dictionary["acquisition"] = {
        "source_locations": [(-0.1, 0.75)],
        "receiver_locations": spyro.create_transect((-0.10, 0.1), (-0.10, 1.4), 10),
        "frequency": 8.0,
    }
    dictionary["time_axis"] = {"final_time": 2.5, "dt": 0.0005}
    wave = spyro.examples.Rectangle_acoustic(dictionary=dictionary)
    wave.multiple_layer_velocity_model([-0.5], [1.5, 3.0])

    wave.forward_solve()

    assert fire.norm(wave.get_function()) < 1e-3
