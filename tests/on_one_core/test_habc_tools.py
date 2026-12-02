"""Unit tests for the tools used in the HABC scheme implemented in spyro.tools.habc_tools.

This test verifies the correct functioning of the tools used in the implementation
of the HABC in spyro. It checks that the absorbing layer is correctly created and
that the velocity profile is correctly extended in the layer using both the point
cloud and nearest point methods. The test is performed for both 2D and 3D cases,
and for both triangular and quadrilateral elements. The expected values are based on
the theoretical velocity model and the geometry of the absorbing layer. The test also
measures the computational cost of the operations.
"""
from pytest import fail, mark
from firedrake import assemble, conditional, ConvergenceError, dx, SpatialCoordinate
from numpy import isclose
from spyro.solvers.acoustic_wave import AcousticWave
from spyro.mpi.spyro_mpi import SpyroEnsemble
from spyro.domains.space import create_function_space
from spyro.tools.abc_set_path_cases import create_folder, path_to_save_abc_case
from spyro.tools.habc_tools import layer_mask_field
from spyro.utils.cost import comp_cost
from tests.on_one_core.test_eikonal import EIKONAL_CONFIG, case_parameter

pytestmark = mark.habc


def wave_dict(element_geometry, dimension, layer_shape, degree_layer):
    """Create a dictionary with parameters for the model.

    Parameters
    ----------
    element_geometry : `str`
        Geometry of the finite element. Options: "T" for triangles/tetrahedra or
        "Q" for quadrilaterals/hexahedra.
    dimension : `int`
        Dimension of the problem. 2 for 2D and 3 for 3D.
    layer_shape : `str`.
        Shape of the absorbing layer, either "rectangular or "hypershape".
    degree_layer : `int` or `float` or `None`
        Degree of the hypershape layer, if applicable. If `None`, it is not used.
    Returns
    -------
    dictionary : `dict`
        Dictionary containing the parameters for the model.
    """

    dictionary = {}
    # Define options for the model. We specify the cell type, variant,
    # degree, dimension and analysis type.
    dictionary["options"] = {
        "cell_type": element_geometry,  # Options: tri/tetra(T) or quad/hexa(Q)
        "variant": "lumped",  # Options: lumped, equispaced or DG.
        "degree": 4 if dimension == 2 else 3,  # p <= 4 for 2D and p <= 3 for 3D
        "dimension": dimension,  # Model dimension
        "analysis": "eikonal",  # Options: transient, modal or eikonal
    }

    # Number of cores for the shot. For simplicity, we keep things serial.
    # spyro however supports both spatial parallelism and "shot" parallelism.
    # Options: automatic (same number of cores for evey processor) or spatial
    dictionary["parallelism"] = {
        "type": "automatic",
    }

    # Define the domain size without the PML or AL. Here we'll assume a domain
    # with a width and depth of 1 km, and a thickness of 1 km for the 3D case.
    if dimension == 2:
        length_z, length_x, length_y = [1.0, 1.0, 0.0]
    elif dimension == 3:
        length_z, length_x, length_y = [1.0, 1.0, 1.0]  # in km
    dictionary["mesh"] = {
        "length_z": length_z,  # depth in km - always positive
        "length_x": length_x,  # width in km - always positive
        "length_y": length_y,  # thickness in km - always positive
        "mesh_type": "firedrake_mesh",
    }

    # Create a source injection operator. Here we use a single source with a
    # Ricker wavelet that has a peak frequency of 5 Hz injected at a specified
    # point of the mesh. We also specify to record the solution at the corners
    # of the domain to verify the efficiency of the absorbing layer.
    dictionary["acquisition"] = {
        "source_locations": (
            [(-length_z / 2.0, length_x / 4.0)]
            if dimension == 2
            else [(-length_z / 2.0, length_x / 4.0, length_y / 2.0)]
        ),
        "frequency": 5.0,  # in Hz
        "receiver_locations": (
            [(-length_z, 0.0), (-length_z, length_x), (0.0, 0.0), (0.0, length_x)]
            if dimension == 2
            else [
                (-length_z, 0.0, 0.0),
                (-length_z, length_x, 0.0),
                (0.0, 0.0, 0),
                (0.0, length_x, 0.0),
                (-length_z, 0.0, length_y),
                (-length_z, length_x, length_y),
                (0.0, 0.0, length_y),
                (0.0, length_x, length_y),
            ]
        ),
    }

    # Define Parameters for absorbing boundary conditions
    dictionary["absorving_boundary_conditions"] = {
        "status": True,  # Activate ABCs
        "abc_type": "hybrid",  # Activate HABC
        "layer_shape": layer_shape,  # Options: rectangular or hypershape
        "degree_layer": degree_layer,  # Float >= 2 (hyp) or None (rec)
    }

    # Define parameters for visualization
    dictionary["visualization"] = {
        # Output folder, one per case for parallel runs (pytest-xdist)
        "output_folder": f"output/habc_tools_test{dimension}d{element_geometry}",
    }

    return dictionary


def preamble_tools(dictionary, edge_length, f_est, dimension):
    """Build the mesh and run the Eikonal analysis.

    Parameters
    ----------
    dictionary : `dict`
        Dictionary containing the parameters for the model.
    edge_length : `float`
        Mesh size in km.
    f_est : `float`, optional
        Factor for the stabilizing term in Eikonal Eq.
    dimension : `int`
        Dimension of the model (2 or 3).

    Returns
    -------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    """

    # ============ MESH FEATURES ============

    # Reference to resource usage
    tRef = comp_cost("tini")

    # Create the acoustic wave object with HABCs
    wave = AcousticWave(dictionary=dictionary)

    # Mesh
    wave.set_mesh(input_mesh_parameters={"edge_length": edge_length})

    # Initial velocity model
    cond = conditional(wave.mesh_x < 0.5, 3.0, 1.5)
    wave.set_initial_velocity_model(conditional=cond)

    # Preamble mesh operations
    wave.mesh_ops.preamble_mesh_operations(wave, f_est=f_est)

    # Estimating computational resource usage
    comp_cost("tfin", tRef=tRef, user_name=wave.path_save + "preamble/MSH_")

    # ============ EIKONAL ANALYSIS ============
    # Reference to resource usage
    tRef = comp_cost("tini")

    # Finding critical points
    wave.layer_ops.critical_boundary_points(wave)

    # Estimating computational resource usage
    comp_cost("tfin", tRef=tRef, user_name=wave.path_save + "preamble/EIK_")

    return wave


def run_tools(wave, method_extend, n_root=1):
    """Test the HABC tools in a bi-material model.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    method_extend : `str`
        Method to extend the velocity profile. Options: "point_cloud" or "nearest_point".
    n_root : `int`, optional
        n-th Root selected as the size of the absorbing layer. Default is 1.

    Returns
    -------
    None
    """

    # Determining layer size
    wave.layer_ops.layer_size_criterion(wave.mesh_parameters.lmin, n_root=n_root)

    # Reference to resource usage
    tRef = comp_cost("tini")

    # Creating mesh with absorbing layer
    wave.layer_ops.create_mesh_with_layer(wave)

    # Updating velocity model
    wave.layer_ops.velocity_abc(wave, method=method_extend)

    # Estimating computational resource usage
    ele_str = "Q" if wave.mesh_ops.quadrilateral else "T"
    ext_str = "CLOUD" if method_extend == "point_cloud" else "NEARP"
    name_cost = wave.path_case_abc + ele_str + "_" + ext_str + "_"
    comp_cost("tfin", tRef=tRef, user_name=name_cost)

    # Expected values
    expect_xmhalf = 3.0
    expect_xphalf = 1.5
    # Relative tolerance, the next integer percentage above the largest deviation
    # (Firedrake 2025.4.1 and 2026.10.0): 0.43 % in 2D and 10.06 % in 3D (see
    # test_habc_tools)
    tolerance = 0.01 if wave.dimension == 2 else 0.11

    # Create layer mask
    method_element = "DQ" if wave.mesh_ops.quadrilateral else "DG"
    V = create_function_space(wave.mesh, method_element, 0)

    # Clipping coordinates to the layer domain
    domain_layer = wave.layer_ops.abc_domain_dimensions(full_hyp=False)
    layer_mask = layer_mask_field(
        wave.mesh_ops.domain_dim,
        wave.mesh,
        wave.dimension,
        wave.mesh_ops.get_spatial_coordinates_abc(wave.mesh, domain_layer),
        V,
        type_marker="mask",
        name_mask="test_mask",
    )

    # Indicators of each side of the velocity interface x = 0.5
    x_coord = SpatialCoordinate(wave.mesh)[1]
    side_xlt = conditional(x_coord < 0.5, 1.0, 0.0)
    side_xge = 1.0 - side_xlt

    # Volume-weighted mean velocity of each region, integrated with the
    # quadrature rule of the model, whose points are the velocity nodes. A
    # node on the interface counts only by its quadrature weight
    dv = dx(**wave.quadrature_rule)
    regions = {
        "Layer x<0.5": (layer_mask * side_xlt, expect_xmhalf),
        "Layer x>=0.5": (layer_mask * side_xge, expect_xphalf),
        "Original x<0.5": ((1.0 - layer_mask) * side_xlt, expect_xmhalf),
        "Original x>=0.5": ((1.0 - layer_mask) * side_xge, expect_xphalf),
    }

    # Verify mean values
    met_str = (
        f"HABC Tools {ele_str}-{ext_str}"
        + f" {wave.layer_ops.case_abc[:-4]} {wave.dimension}D. "
    )
    for region, (indicator, exp_value) in regions.items():
        mean_val = assemble(wave.c * indicator * dv) / assemble(indicator * dv)
        cmp_str = f"{region}: Expected {exp_value:.5f}, got = {mean_val:.5f}"
        assert isclose(mean_val / exp_value, 1.0, atol=tolerance), (
            "✗ " + met_str + "  → " + cmp_str
        )
        SpyroEnsemble.print("✓ " + met_str + "Verified: " + cmp_str)

    # Renaming the folder if degree_layer is modified
    wave.layer_ops.rename_folder_habc()


@mark.newer_firedrake
@mark.parametrize(
    "element_geometry, dimension", [("T", 2), ("Q", 2), ("T", 3), ("Q", 3)]
)
def test_habc_tools(element_geometry, dimension):
    """Test of HABC tools for 2D and 3D case.

    Parameters
    ----------
    element_geometry : `str`
        Geometry of the finite element. Options: "T" for triangles/tetrahedra or
        "Q" for quadrilaterals/hexahedra.
    dimension : `int`
        Dimension of the model (2 or 3).

    Returns
    -------
    None

    Notes
    -----
    The Eikonal analysis uses the default settings of preamble_mesh_operations
    ('nearest_node' source, consistent elements, degree 2), so the mesh size and
    f_est are those of test_eikonal.py for these settings (EIKONAL_CONFIG):
    100 m in 2D and 150 m in 3D. The minimum Eikonal values (theoretical
    83.333 ms) and the choice of f_est are documented in
    tests/documentation_tests/eikonal.md.

    The check compares the volume-weighted mean velocity of each region (layer
    or original domain, x < 0.5 or x >= 0.5) with 3.0 or 1.5 km/s. The 3D mesh
    has 7 cells per side, so the middle column of cells spans x = 3/7 to 4/7
    and crosses the interface x = 0.5. These cells have a single velocity, so
    one medium extends past the interface, and the installations assign these
    cells differently: with Firedrake 2025.4.1 the slower medium falls on the
    side x < 0.5, and with 2026.10.0 the faster medium falls on the side
    x >= 0.5. Largest deviations:

    Case   Version     Largest deviation   Region
    T-2D   2025.4.1         0.41 %         layer, x >= 0.5
           2026.10.0        0.43 %         original, x < 0.5
    Q-2D   both             0.00 %         -
    T-3D   2025.4.1         4.24 %         original, x < 0.5
           2026.10.0        5.57 %         layer, x >= 0.5
    Q-3D   2025.4.1         8.33 %         original, x < 0.5
           2026.10.0       10.06 %         original, x >= 0.5

    The tolerance is the next integer percentage above the largest deviation of
    both versions: 1 % in 2D and 11 % in 3D.
    """

    SpyroEnsemble.print(
        "\n"
        + 50 * "="
        + f"\nTesting HABC Tools with {element_geometry} "
        + f"elements for {dimension}D case\n"
        + 50 * "="
    )

    # ============ SIMULATION PARAMETERS ============

    # Mesh size (in km) and factor for the stabilizing term in Eikonal equation,
    # those of test_eikonal.py for the default Eikonal settings (see Notes)
    case = ("nearest_node", dimension, "consistent", element_geometry)
    edge_length = case_parameter(EIKONAL_CONFIG["edge_length"], case)
    f_est = case_parameter(EIKONAL_CONFIG["f_est"], case)

    # Get simulation parameters
    SpyroEnsemble.print(f"\nMesh Size: {1e3 * edge_length:.3f} m")
    SpyroEnsemble.print(f"Eikonal Stabilizing Factor: {f_est:.2f}")

    # ============ HABC PARAMETERS ============

    # Hyperellipse degrees
    if element_geometry == "T":
        layer_shape = "hypershape"
        degree_layer = 2.0
    else:
        layer_shape = "rectangular"
        degree_layer = None

    # ============ INPUT DATA ============

    # Create dictionary with parameters for the model
    dictionary = wave_dict(element_geometry, dimension, layer_shape, degree_layer)

    # ============ MESH AND EIKONAL ============

    # Creating mesh and performing eikonal analysis
    wave = preamble_tools(dictionary, edge_length, f_est, dimension)

    # ============ HABC TOOLS ============

    try:
        # Testing tools for the HABC implementation
        for method_extend in ["point_cloud", "nearest_point"]:
            # Method to extend the velocity profile in the absorbing layer
            SpyroEnsemble.print(
                "\n" + 30 * "=" + f"\nTesting Method: {method_extend}\n" + 30 * "="
            )

            # Determining the case for the folder name
            str_id = element_geometry + (
                "CL" if method_extend == "point_cloud" else "NP"
            )
            output_folder = wave.output_folder + f"/ht_test{dimension}d{str_id}"

            # Updating the paths for saving the results
            (
                wave.layer_ops.path_save,
                wave.layer_ops.case_absl,
                wave.layer_ops.path_case_absl,
            ) = path_to_save_abc_case(
                wave.abc_type,
                abc_boundary_layer_shape=wave.abc_boundary_layer_shape,
                abc_deg_layer=wave.abc_deg_layer,
                abc_reference_freq=wave.abc_reference_freq,
                output_folder=output_folder,
            )

            # The general paths are implicitly updated in the wave object. That is,
            # wave.path_save, wave.path_case_abc, and wave.case_abc are updated with
            # the new values returned by path_to_save_abc_case method for the ABC
            # current manager (PML, HABC or NRBC). This ensures that the results
            # of the HABC tools are saved in the correct folder for each test case.
            create_folder(wave.path_save)
            create_folder(wave.path_case_abc)

            # Running the HABC tools
            run_tools(wave, method_extend)

    except ConvergenceError as e:
        fail(f"Checking HABC tools {dimension}D raised an exception: {str(e)}")
