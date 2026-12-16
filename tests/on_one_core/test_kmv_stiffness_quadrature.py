"""Tests of the stiffness quadrature rules of the KMV triangles and tetrahedra."""

import itertools
import math

import firedrake as fire
import numpy as np
import pytest
import scipy.linalg
from FIAT.kong_mulder_veldhuizen import KongMulderVeldhuizen
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import ufc_simplex

import spyro
from spyro.domains.quadrature import (
    kmv_stiffness_points_and_weights,
    kmv_stiffness_rule,
    quadrature_rules,
    simplex_orbit,
)

# Number of points of the rule of each (dimension, degree)
NUM_POINTS = {(2, 2): 6, (2, 3): 7, (2, 4): 15, (3, 2): 14, (3, 3): 21, (3, 4): 60}

# Dimensions and degrees of the FIAT KMV simplices. The FIAT of the Firedrake release
# builds a degree-3 tetrahedron whose face traces have degree 5, so it is not the
# space of Geevers, Mulder and van der Vegt (2019), and has no degree-4 tetrahedron.
# The marks are not strict, so the tests pass once a FIAT release with both elements
# is installed.
FIAT_KMV_CELLS = [
    (2, 2),
    (2, 3),
    (2, 4),
    (3, 2),
    pytest.param(
        3,
        3,
        marks=pytest.mark.xfail(
            reason="Released FIAT KMV tetrahedron of degree 3 has the wrong space"
        ),
    ),
    pytest.param(
        3,
        4,
        marks=pytest.mark.xfail(
            raises=NotImplementedError,
            reason="Released FIAT has no KMV tetrahedron of degree 4",
        ),
    ),
]


def kmv_element(dimension: int, degree: int) -> KongMulderVeldhuizen:
    """Return the FIAT KMV simplex.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.

    Returns
    -------
    FIAT.kong_mulder_veldhuizen.KongMulderVeldhuizen
        The KMV simplex of the given dimension and degree.
    """
    return KongMulderVeldhuizen(ufc_simplex(dimension), degree)


def first_derivatives(dimension: int) -> list[tuple[int, ...]]:
    """Return the multi-indices of the first derivatives.

    Parameters
    ----------
    dimension : int
        Dimension of the space.

    Returns
    -------
    list of tuple of int
        The multi-index of the derivative along each coordinate.
    """
    return [tuple(np.eye(dimension, dtype=int)[i]) for i in range(dimension)]


@pytest.mark.parametrize("dimension, degree", list(NUM_POINTS))
def test_rule_points_and_weights(dimension: int, degree: int) -> None:
    """Each rule has the published size, positive weights and points in the cell.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    points, weights = kmv_stiffness_points_and_weights(dimension, degree)
    num_points = NUM_POINTS[dimension, degree]
    assert points.shape == (num_points, dimension)
    assert len(weights) == num_points
    assert len(np.unique(points.round(12), axis=0)) == num_points
    assert np.all(weights > 0)
    volume = 1 / math.factorial(dimension)
    assert np.isclose(weights.sum(), volume, rtol=1e-14, atol=0)
    assert np.all(points >= 0) and np.all(points.sum(axis=1) <= 1)


@pytest.mark.parametrize("dimension, degree", FIAT_KMV_CELLS)
def test_rule_is_exact_on_stiffness_space(dimension: int, degree: int) -> None:
    """Each rule integrates P_(degree-1) times the KMV derivatives exactly.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    element = kmv_element(dimension, degree)
    points, weights = kmv_stiffness_points_and_weights(dimension, degree)
    reference = create_quadrature(ufc_simplex(dimension), 24)
    monomial_exponents = [
        alpha
        for total in range(degree)
        for alpha in itertools.product(range(total + 1), repeat=dimension)
        if sum(alpha) == total
    ]

    def integrands(x: np.ndarray) -> np.ndarray:
        """Return the products of the monomials and KMV derivatives at points.

        Parameters
        ----------
        x : numpy.ndarray
            Points of shape ``(n, dimension)``.

        Returns
        -------
        numpy.ndarray
            Values of shape ``(monomials, dimension * basis functions, n)``.
        """
        tabulation = element.tabulate(1, x)
        derivatives = np.vstack(
            [tabulation[alpha] for alpha in first_derivatives(dimension)]
        )
        monomials = np.array(
            [np.prod(x ** np.array(alpha), axis=1) for alpha in monomial_exponents]
        )
        return np.einsum("ip,jp->ijp", monomials, derivatives)

    exact = integrands(reference.get_points()) @ reference.get_weights()
    approximate = integrands(points) @ weights
    assert np.allclose(approximate, exact, rtol=0, atol=1e-13 * np.abs(exact).max())


@pytest.mark.parametrize("dimension, degree", FIAT_KMV_CELLS)
def test_rule_is_spurious_free(dimension: int, degree: int) -> None:
    """Only the constants have a zero gradient at all the points of each rule.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    element = kmv_element(dimension, degree)
    points, _ = kmv_stiffness_points_and_weights(dimension, degree)
    tabulation = element.tabulate(1, points)
    gradients = np.vstack(
        [tabulation[alpha].T for alpha in first_derivatives(dimension)]
    )
    rank = np.linalg.matrix_rank(gradients, tol=1e-10)
    assert rank == element.space_dimension() - 1


def test_simplex_orbit_sizes() -> None:
    """Each orbit type has the number of points of its symmetry class."""
    assert len(simplex_orbit("[3]", ())) == 1
    assert len(simplex_orbit("[2,1]", (0.1,))) == 3
    assert len(simplex_orbit("[1,1,1]", (0.1, 0.2))) == 6
    assert len(simplex_orbit("[4]", ())) == 1
    assert len(simplex_orbit("[3,1]", (0.1,))) == 4
    assert len(simplex_orbit("[2,2]", (0.1,))) == 6
    assert len(simplex_orbit("[2,1,1]", (0.1, 0.2))) == 12
    # The generator of "[2,2]" is (d, d, 1/2 - d, 1/2 - d)
    assert simplex_orbit("[2,2]", (0.1,))[0] == pytest.approx((0.1, 0.1, 0.4))


def test_simplex_orbit_rejects_wrong_parameters() -> None:
    """An orbit type with the wrong number of parameters is rejected."""
    with pytest.raises(ValueError):
        simplex_orbit("[2,1]", ())


@pytest.mark.parametrize("dimension, degree", [(2, 5), (3, 5), (1, 2)])
def test_unsupported_degree_raises(dimension: int, degree: int) -> None:
    """A dimension and degree without a published rule are rejected.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    with pytest.raises(ValueError):
        kmv_stiffness_rule(dimension, degree)


def test_quadrature_rules_select_stiffness_rule() -> None:
    """KMV cells of degrees 2 to 4 use the stiffness rule and others the KMV rule."""
    meshes = {2: fire.UnitSquareMesh(1, 1), 3: fire.UnitCubeMesh(1, 1, 1)}
    for dimension, mesh in meshes.items():
        qr_x, qr_k, _ = quadrature_rules(fire.FunctionSpace(mesh, "KMV", 3))
        assert qr_x == {"scheme": "KMV", "degree": 3}
        assert len(qr_k["scheme"].point_set.points) == NUM_POINTS[dimension, 3]

    qr_x, qr_k, _ = quadrature_rules(fire.FunctionSpace(meshes[2], "KMV", 5))
    assert qr_k == qr_x == {"scheme": "KMV", "degree": 5}


def maximum_stable_dt(
    mesh: fire.MeshGeometry, degree: int, stiffness_rule: dict
) -> float:
    """Return the maximum stable time step of the lumped KMV wave equation.

    The leapfrog scheme is stable for ``dt < 2 / sqrt(lambda_max)``, with
    ``lambda_max`` the largest eigenvalue of ``M^-1 K`` for the lumped mass matrix
    ``M`` and the stiffness matrix ``K``, at unit velocity.

    Parameters
    ----------
    mesh : firedrake.MeshGeometry
        A mesh of triangles.
    degree : int
        Degree of the KMV space.
    stiffness_rule : dict
        Measure keyword arguments of the quadrature rule of the stiffness matrix.

    Returns
    -------
    float
        The maximum stable time step.
    """
    V = fire.FunctionSpace(mesh, "KMV", degree)
    u = fire.TrialFunction(V)
    v = fire.TestFunction(V)
    mass = u * v * fire.dx(scheme="KMV", degree=degree)
    stiffness = fire.inner(fire.grad(u), fire.grad(v)) * fire.dx(**stiffness_rule)
    K = fire.assemble(stiffness).M.handle.convert("dense").getDenseArray()
    M = fire.assemble(mass).M.handle.convert("dense").getDenseArray()
    scale = 1 / np.sqrt(np.diag(M))
    eigenvalues = scipy.linalg.eigvalsh(scale[:, None] * K * scale[None, :])
    return 2 / np.sqrt(eigenvalues.max())


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_stiffness_rule_raises_maximum_dt_on_triangles(degree: int) -> None:
    """The stiffness rule allows a larger time step than the KMV rule on triangles.

    Parameters
    ----------
    degree : int
        Degree of the KMV triangle.
    """
    mesh = fire.UnitSquareMesh(3, 3, diagonal="crossed")
    kmv_rule = {"scheme": "KMV", "degree": degree}
    dt_kmv = maximum_stable_dt(mesh, degree, kmv_rule)
    dt_stiffness = maximum_stable_dt(
        mesh, degree, {"scheme": kmv_stiffness_rule(2, degree)}
    )
    assert dt_stiffness > 1.1 * dt_kmv


def test_pml_forward_and_modal_stiffness_use_stiffness_rule() -> None:
    """The PML solver and the time-step estimate integrate the stiffness alike."""
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 3},
        "mesh": {"length_z": 0.75, "length_x": 1.5, "h": 0.1},
        "acquisition": {
            "source_locations": [(-0.1, 0.75)],
            "receiver_locations": spyro.create_transect((-0.1, 0.1), (-0.1, 1.4), 5),
            "frequency": 8.0,
        },
        "time_axis": {"final_time": 0.1, "dt": 0.001},
    }
    wave = spyro.examples.Rectangle_acoustic(dictionary=dictionary)
    assert wave.abc_type == spyro.utils.typing.AbsorbingBCsType.PML
    wave.set_initial_velocity_model(constant=1.5)
    wave._initialize_model_parameters()
    wave.matrix_building()

    stiffness_rule = wave.stiffness_quadrature_rule["scheme"]
    forward_rules = [
        integral.metadata().get("quadrature_rule") for integral in wave.rhs.integrals()
    ]
    assert any(rule is stiffness_rule for rule in forward_rules)
    stiffness, _ = wave.modal_weak_forms()
    for integral in stiffness.integrals():
        assert integral.metadata()["quadrature_rule"] is stiffness_rule
