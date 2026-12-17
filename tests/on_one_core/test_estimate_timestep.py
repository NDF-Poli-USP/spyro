import math
import spyro
from spyro import create_transect
from spyro.mpi.spyro_mpi import SpyroEnsemble


def test_estimate_timestep_mlt():
    rectangle_dictionary = {}
    rectangle_dictionary["options"] = {
        # simplexes such as triangles or tetrahedra (T) or quadrilaterals (Q)
        "cell_type": "T",
        "variant": "lumped",
    }
    rectangle_dictionary["mesh"] = {
        "length_z": 0.75,  # depth in km - always positive
        "length_x": 1.5,
        "h": 0.05,
    }
    rectangle_dictionary["acquisition"] = {
        "source_locations": [(-0.1, 0.75)],
        "receiver_locations": create_transect((-0.10, 0.1), (-0.10, 1.4), 50),
        "frequency": 8.0,
    }
    rectangle_dictionary["time_axis"] = {
        "final_time": 1.0,  # Final time for event
    }
    wave = spyro.examples.Rectangle_acoustic(
        dictionary=rectangle_dictionary
    )
    layer_values = [1.5, 3.0]
    z_switches = [-0.5]
    wave.multiple_layer_velocity_model(z_switches, layer_values)

    # Tests value and if stable for 0.7 times estimated timestep. The reference
    # values are for the stiffness matrix integrated with the KMV stiffness rule
    # (spyro.domains.quadrature.kmv_stiffness_rule), whose largest eigenvalue is
    # about half that of the matrix integrated with the KMV mass rule.
    maxdt = wave.get_and_set_maximum_dt(fraction=0.7)
    SpyroEnsemble.print(f"Timestep (in ms) considering a fraction of 0.7: {1e3 * maxdt}")
    test1 = math.isclose(maxdt, 0.000892857, rel_tol=1e-3)

    test2 = False
    try:
        wave.forward_solve()
        test2 = True
    except AssertionError:
        test2 = False

    # Tests value and if unstable for 1.1 times estimated timestep
    wave.current_time = 0.0
    maxdt = wave.get_and_set_maximum_dt(fraction=1.1)
    SpyroEnsemble.print(f"Timestep (in ms) considering a fraction of 1.1: {1e3 * maxdt}")
    test3 = math.isclose(maxdt, 0.00140449438, rel_tol=1e-3)

    test4 = False
    try:
        wave.forward_solve()
        test4 = False
    except AssertionError:
        test4 = True

    SpyroEnsemble.print(f"Test 1: {test1}")
    SpyroEnsemble.print(f"Test 2: {test2}")
    SpyroEnsemble.print(f"Test 3: {test3}")
    SpyroEnsemble.print(f"Test 4: {test4}")

    assert all([test1, test2, test3, test4])


if __name__ == "__main__":
    test_estimate_timestep_mlt()
