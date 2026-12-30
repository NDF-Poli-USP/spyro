"""Boundaries of the 3D coupled wave: solid y faces and unstructured hexahedra."""

from types import SimpleNamespace

import firedrake as fire
import numpy as np

from spyro.receivers.Receivers import Receivers
from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave
from spyro.utils.typing import WaveType
from spyro.version_control import get_compute_device


def small_coupled_box() -> AcousticElasticWave:
    """Return a coupled wave on a small tetrahedral box with every face tagged.

    Returns
    -------
    AcousticElasticWave
        Fluid above z = -0.2 km, solid below, in a 0.4 km cube whose box mesh
        tags the y faces 5 and 6.
    """
    d = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 1, "dimension": 3},
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 0.4,
            "length_x": 0.4,
            "length_y": 0.4,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
            "edge_length": 0.1,
            "interface_z": -0.2,
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.1, 0.2, 0.2)],
            "frequency": 5.0,
            "delay": 0.2,
            "delay_type": "time",
            "amplitude": 1.0,
            "receiver_locations": [(-0.15, 0.2, 0.2)],
            "use_vertex_only_mesh": False,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.002,
            "dt": 0.001,
            "output_frequency": 10**9,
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
            "density_fluid": 1.0,
            "density_solid": 2.0,
            "p_wave_velocity": 3.0,
            "s_wave_velocity": 1.5,
            "real_velocity_file": None,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "absorb_top": True,
            "absorb_bottom": True,
            "absorb_left": True,
            "absorb_right": True,
            "absorb_front": True,
            "absorb_back": True,
            "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
        },
    }
    return AcousticElasticWave(d)


def test_solid_absorbs_on_the_y_faces() -> None:
    """The 3D solid problem has absorbing terms on the y faces, ds(5) and ds(6)."""
    wave = small_coupled_box()
    wave.forward_solve()
    form = wave.solid_solver._problem.F
    facets = {
        itg.subdomain_id()
        for itg in form.integrals()
        if itg.integral_type() == "exterior_facet"
    }
    assert {5, 6} <= facets
    assert np.all(np.isfinite(wave.forward_solution_receivers))


def test_receivers_on_unstructured_hexahedra() -> None:
    """Point data on a hexahedral mesh that is not extruded, through a vertex-only mesh."""
    mesh = fire.UnitCubeMesh(2, 2, 2, hexahedral=True)
    space = fire.FunctionSpace(
        mesh, fire.FiniteElement("Q", fire.hexahedron, 2, variant="spectral")
    )
    points = [(0.13, 0.71, 0.42), (0.52, 0.37, 0.66)]
    wave = SimpleNamespace(
        automatic_adjoint=False,
        function_space=space,
        wave_type=WaveType.ISOTROPIC_ACOUSTIC,
        comm=None,
        dimension=3,
        degree=2,
        cell_type="quadrilateral",
        use_vertex_only_mesh=True,
        compute_device=get_compute_device("cpu"),
        receiver_locations=points,
        number_of_receivers=len(points),
    )
    receivers = Receivers(wave)
    x = fire.SpatialCoordinate(mesh)
    field = fire.Function(space).interpolate(x[0] * x[1] + x[2] ** 2)
    readings = fire.assemble(receivers.receiver_interpolator(field)).dat.data_ro
    expected = field.at(points)
    np.testing.assert_allclose(
        np.asarray(readings)[np.argsort(receivers.vom_input_indices)],
        expected,
        rtol=0,
        atol=1e-12,
    )
