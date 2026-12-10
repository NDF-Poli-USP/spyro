"""Element-level tests of the FUSE ML3n32 mass-lumped tetrahedron.

The reference is Geevers, Mulder and van der Vegt (2018), Table 2. The paper's
data is checked on its own first, in 50 digit arithmetic. FIAT's
``KongMulderVeldhuizen`` element of degree 3 is then checked against the paper,
not assumed correct, and the FUSE element is checked against both.

FIAT's element has the paper's nodes and weights, but since FIAT PR #177
("Spectral KMV", 2025-09-10) not the paper's space U: the two spaces share 28 of
32 dimensions, and the lumping rule is not exact on FIAT's space times P1. The
tests of those properties are expected to fail for FIAT (``KMV_SPACE_XFAIL``).
"""

from itertools import permutations
from math import factorial

import FIAT
import mpmath
import numpy as np
import pytest

from spyro.version_control import is_fuse_available

if not is_fuse_available():
    pytest.skip("FUSE is not installed", allow_module_level=True)

from spyro.domains import fuse_elements  # noqa: E402

DEGREE = 3
DATA = fuse_elements._ELEMENTS[DEGREE]
NUM_DOFS = 32
ORBIT_SIZES = (4, 12, 12, 4)
DOFS_PER_ENTITY = {0: 1, 1: 2, 2: 3, 3: 4}

# U (x) P1: the space the lumping rule must integrate exactly.
KMV_SPACE_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="FIAT's KMV degree 3 space is not Table 2's U since FIAT PR #177",
)

EXACTNESS_MONOMIALS = sorted(
    set(fuse_elements._products(DATA.exponents, fuse_elements._monomials(1)))
)


def table2_mp() -> list[tuple[tuple, mpmath.mpf]]:
    """Return the orbits of Table 2 in 50 digit arithmetic.

    The values are transcribed from the paper here, independently of the
    module's floating point table.

    Returns
    -------
    list of tuple
        For each orbit, the barycentric coordinates of its representative
        point and the weight of its nodes on the UFC tetrahedron.
    """
    mpmath.mp.dps = 50
    sqrt2 = mpmath.sqrt(2)
    a = (3 - mpmath.sqrt(3 * (sqrt2 - 1))) / 6
    b = (4 - sqrt2) / 12
    c = mpmath.mpf(1) / 6
    return [
        ((1, 0, 0, 0), (41 - 9 * sqrt2) / 41160),
        ((1 - a, a, 0, 0), (8 + 9 * sqrt2) / 13720),
        ((1 - 2 * b, b, b, 0), (10 - sqrt2) / 1715),
        ((1 - 3 * c, c, c, c), mpmath.mpf(3) / 140),
    ]


def orbit_points(representative: tuple) -> list[tuple]:
    """Return the distinct permutations of barycentric coordinates.

    Parameters
    ----------
    representative : tuple
        Barycentric coordinates of one point of the orbit.

    Returns
    -------
    list of tuple
        Every distinct reordering of the coordinates: the orbit of the point
        under the symmetries of the tetrahedron.
    """
    points = {}
    for perm in permutations(representative):
        points.setdefault(tuple(round(float(x), 12) for x in perm), perm)
    return list(points.values())


def ufc_integral(alpha: tuple) -> mpmath.mpf:
    """Integrate a barycentric monomial exactly over the UFC tetrahedron.

    Parameters
    ----------
    alpha : tuple of int
        Exponents of the monomial.

    Returns
    -------
    mpmath.mpf
        ``|T| 3! prod(alpha_i!) / (|alpha| + 3)!`` with ``|T| = 1/6``.
    """
    numerator = np.prod([factorial(k) for k in alpha]) * factorial(3)
    return mpmath.mpf(int(numerator)) / factorial(sum(alpha) + 3) / 6


def barycentric_monomials(ref_el, points: np.ndarray, exponents) -> np.ndarray:
    """Evaluate barycentric monomials of a FIAT cell at points.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        The cell.
    points : numpy.ndarray
        Points of shape ``(n, 3)``.
    exponents : sequence of tuple of int
        Exponents of the monomials.

    Returns
    -------
    numpy.ndarray
        Values of shape ``(len(exponents), n)``.
    """
    lam = np.asarray(ref_el.compute_barycentric_coordinates(points))
    return np.array([np.prod(lam ** np.array(e), axis=1) for e in exponents])


def node_points(element) -> np.ndarray:
    """Return the points of a nodal FIAT element's point evaluations.

    Parameters
    ----------
    element : FIAT.finite_element.CiarletElement
        A nodal element.

    Returns
    -------
    numpy.ndarray
        The node points, in the element's node order.
    """
    return np.array(
        [next(iter(node.get_point_dict())) for node in element.dual_basis()]
    )


def random_points(ref_el, n: int = 50) -> np.ndarray:
    """Return random points inside a FIAT tetrahedron.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        The cell.
    n : int, optional
        Number of points. Default is 50.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n, 3)``.
    """
    lam = np.random.default_rng(0).dirichlet(np.ones(4), size=n)
    return lam @ np.array(ref_el.get_vertices())


@pytest.fixture(scope="module")
def fuse_element():
    """Return the FIAT form of the FUSE ML3n32 element.

    Returns
    -------
    FIAT.finite_element.CiarletElement
        The element.
    """
    return fuse_elements.mass_lumped_tetrahedron_triple(DEGREE).to_fiat()


@pytest.fixture(scope="module")
def kmv_element():
    """Return FIAT's ``KongMulderVeldhuizen`` element of degree 3.

    Returns
    -------
    FIAT.finite_element.CiarletElement
        The element, on the UFC tetrahedron.
    """
    return FIAT.KongMulderVeldhuizen(FIAT.ufc_simplex(3), DEGREE)


def test_table2_rule_is_exact_on_U_times_P1():
    """The rule of Table 2 integrates all of U (x) P1 exactly (50 digits)."""
    orbits = table2_mp()
    assert [len(orbit_points(r)) for r, _ in orbits] == list(ORBIT_SIZES)
    assert all(w > 0 for _, w in orbits)
    for alpha in EXACTNESS_MONOMIALS:
        rule = sum(
            w
            * sum(mpmath.fprod(x**k for x, k in zip(p, alpha)) for p in orbit_points(r))
            for r, w in orbits
        )
        assert abs(rule - ufc_integral(alpha)) < mpmath.mpf(10) ** -45, alpha


def test_table2_weights_are_rederived():
    """Solving the exactness equations for the weights gives Table 2's."""
    orbits = table2_mp()
    matrix = mpmath.matrix(
        [
            [
                sum(
                    mpmath.fprod(x**k for x, k in zip(p, alpha))
                    for p in orbit_points(r)
                )
                for r, _ in orbits
            ]
            for alpha in EXACTNESS_MONOMIALS
        ]
    )
    rhs = mpmath.matrix([ufc_integral(alpha) for alpha in EXACTNESS_MONOMIALS])
    weights, residual = mpmath.qr_solve(matrix, rhs)
    assert residual < mpmath.mpf(10) ** -45
    for w, (_, expected) in zip(weights, orbits):
        assert abs(w - expected) < mpmath.mpf(10) ** -45


def test_module_table_matches_table2():
    """The module's floating point table matches the 50 digit transcription."""
    for orbit, (representative, weight) in zip(DATA.orbits, table2_mp()):
        np.testing.assert_allclose(
            orbit.barycentric(), [float(x) for x in representative], atol=1e-15
        )
        assert orbit.weight == pytest.approx(float(weight), rel=1e-15)


def test_space_dimension_and_contents():
    """U has dimension 32, contains P3, and has maximum degree 5."""
    ref_el = FIAT.ufc_simplex(3)
    space = fuse_elements.BarycentricMonomialSpace(
        DATA.name, DATA.exponents, DATA.subdegree
    )
    poly_set = space.to_ON_polynomial_set(ref_el)
    assert poly_set.get_num_members() == NUM_DOFS
    assert space.maxdegree == 5
    p3 = FIAT.polynomial_set.ONPolynomialSet(ref_el, 3)
    pts = random_points(ref_el, 200)
    basis = poly_set.tabulate(pts)[(0, 0, 0)]
    cubic = p3.tabulate(pts)[(0, 0, 0)]
    projection = np.linalg.lstsq(basis.T, cubic.T, rcond=None)
    assert np.abs(basis.T @ projection[0] - cubic.T).max() < 1e-12


@pytest.mark.parametrize("which", ["fuse", "kmv"])
def test_entity_dofs(which, fuse_element, kmv_element):
    """Both elements have 32 nodes: 1 per vertex, 2 per edge, 3 per face, 4 inside."""
    element = fuse_element if which == "fuse" else kmv_element
    assert element.space_dimension() == NUM_DOFS
    for dim, entities in element.entity_dofs().items():
        assert all(len(d) == DOFS_PER_ENTITY[dim] for d in entities.values())


@pytest.mark.parametrize("which", ["fuse", "kmv"])
def test_nodes_are_table2_orbits(which, fuse_element, kmv_element):
    """Each element's nodes are exactly the orbits of Table 2."""
    element = fuse_element if which == "fuse" else kmv_element
    ref_el = element.get_reference_element()
    nodes = np.sort(
        ref_el.compute_barycentric_coordinates(node_points(element)), axis=1
    )
    expected = np.sort(
        [[float(x) for x in p] for r, _ in table2_mp() for p in orbit_points(r)],
        axis=1,
    )
    nodes = nodes[np.lexsort(nodes.T)]
    expected = expected[np.lexsort(expected.T)]
    np.testing.assert_allclose(nodes, expected, atol=1e-14)


@pytest.mark.parametrize("which", ["fuse", pytest.param("kmv", marks=KMV_SPACE_XFAIL)])
def test_element_space_is_U(which, fuse_element, kmv_element):
    """Each element interpolates every spanning monomial of U exactly.

    With 32 nodes and dim U = 32, this shows the element's space is U.
    """
    element = fuse_element if which == "fuse" else kmv_element
    ref_el = element.get_reference_element()
    pts = random_points(ref_el)
    nodal_values = barycentric_monomials(ref_el, node_points(element), DATA.exponents)
    basis = element.tabulate(0, pts)[(0, 0, 0)]
    exact = barycentric_monomials(ref_el, pts, DATA.exponents)
    assert np.abs(nodal_values @ basis - exact).max() < 1e-12


def test_kmv_rule_matches_table2(kmv_element):
    """FIAT's KMV degree 3 rule has the nodes and weights of Table 2."""
    ref_el = kmv_element.get_reference_element()
    rule = FIAT.create_quadrature(ref_el, DEGREE, scheme="KMV")
    nodes = np.sort(ref_el.compute_barycentric_coordinates(rule.get_points()), axis=1)
    for representative, weight in table2_mp():
        key = np.sort([float(x) for x in representative])
        mask = np.isclose(nodes, key, atol=1e-14).all(axis=1)
        assert mask.sum() == len(orbit_points(representative))
        np.testing.assert_allclose(rule.get_weights()[mask], float(weight), rtol=1e-14)


def test_fuse_rule_weights(fuse_element):
    """The FUSE rule's weights are positive and sum to the cell volume."""
    rule = fuse_elements.mass_lumped_tetrahedron_quadrature(DEGREE)
    ref_el = fuse_element.get_reference_element()
    assert rule.ref_el is ref_el or rule.ref_el == ref_el
    assert (rule.weights > 0).all()
    assert rule.weights.sum() == pytest.approx(ref_el.volume(), rel=1e-14)
    np.testing.assert_allclose(rule.point_set.points, node_points(fuse_element))


@pytest.mark.parametrize("which", ["fuse", pytest.param("kmv", marks=KMV_SPACE_XFAIL)])
def test_rule_is_exact_on_element_space_times_P1(which, fuse_element, kmv_element):
    """Each element's lumping rule integrates (element space) x P1 exactly.

    This is the condition of the paper that the mass lumping keeps the order
    of convergence.
    """
    element = fuse_element if which == "fuse" else kmv_element
    ref_el = element.get_reference_element()
    if which == "fuse":
        rule = fuse_elements.mass_lumped_tetrahedron_quadrature(DEGREE)
        points, weights = rule.point_set.points, rule.weights
    else:
        rule = FIAT.create_quadrature(ref_el, DEGREE, scheme="KMV")
        points, weights = rule.get_points(), rule.get_weights()
    reference = FIAT.create_quadrature(ref_el, 12)
    linear = fuse_elements._monomials(1)

    def products(x):
        phi = element.tabulate(0, x)[(0, 0, 0)]
        return (phi[:, None] * barycentric_monomials(ref_el, x, linear)[None]).reshape(
            -1, len(x)
        )

    exact = products(reference.get_points()) @ reference.get_weights()
    lumped = products(points) @ weights
    assert np.abs(lumped - exact).max() < 1e-14


def test_fuse_lumped_mass_is_diagonal(fuse_element):
    """The mass matrix computed with the lumping rule is diagonal."""
    rule = fuse_elements.mass_lumped_tetrahedron_quadrature(DEGREE)
    phi = fuse_element.tabulate(0, rule.point_set.points)[(0, 0, 0)]
    mass = (phi * rule.weights) @ phi.T
    off_diagonal = mass - np.diag(np.diag(mass))
    assert np.abs(off_diagonal).max() < 1e-14
    np.testing.assert_allclose(np.diag(mass), rule.weights, rtol=1e-13)


@pytest.fixture(scope="module")
def kmv_to_fuse(fuse_element, kmv_element):
    """Return the affine map from the UFC to the FUSE tetrahedron.

    Returns
    -------
    callable
        Maps points of shape ``(n, 3)`` on the UFC tetrahedron, vertex ``i``
        to vertex ``i``.
    """
    kmv_ref = kmv_element.get_reference_element()
    fuse_vertices = np.array(fuse_element.get_reference_element().get_vertices())

    def to_fuse(points):
        return (
            np.asarray(kmv_ref.compute_barycentric_coordinates(points)) @ fuse_vertices
        )

    return to_fuse


def match_nodes(fuse_points: np.ndarray, mapped_points: np.ndarray) -> np.ndarray:
    """Match points mapped to the FUSE tetrahedron with the FUSE nodes.

    Parameters
    ----------
    fuse_points : numpy.ndarray
        The FUSE element's node points.
    mapped_points : numpy.ndarray
        Points mapped from the UFC tetrahedron.

    Returns
    -------
    numpy.ndarray
        For each mapped point, the index of the FUSE node it coincides with.
    """
    distance = np.linalg.norm(mapped_points[:, None] - fuse_points[None], axis=2)
    order = distance.argmin(axis=1)
    assert sorted(order) == list(range(len(fuse_points)))
    assert distance[np.arange(len(order)), order].max() < 1e-13
    return order


def test_fuse_nodes_and_weights_match_kmv(fuse_element, kmv_element, kmv_to_fuse):
    """FUSE and KMV degree 3 have the same nodes and scaled weights."""
    kmv_ref = kmv_element.get_reference_element()
    kmv_rule = FIAT.create_quadrature(kmv_ref, DEGREE, scheme="KMV")
    fuse_rule = fuse_elements.mass_lumped_tetrahedron_quadrature(DEGREE)
    fuse_nodes = node_points(fuse_element)
    match_nodes(fuse_nodes, kmv_to_fuse(node_points(kmv_element)))

    order = match_nodes(fuse_nodes, kmv_to_fuse(kmv_rule.get_points()))
    kmv_weights = np.empty(NUM_DOFS)
    kmv_weights[order] = kmv_rule.get_weights()
    scale = fuse_element.get_reference_element().volume() / kmv_ref.volume()
    np.testing.assert_allclose(fuse_rule.weights, kmv_weights * scale, rtol=1e-13)


@KMV_SPACE_XFAIL
def test_fuse_basis_matches_kmv(fuse_element, kmv_element, kmv_to_fuse):
    """FUSE and KMV degree 3 have the same basis after the affine map."""
    kmv_ref = kmv_element.get_reference_element()
    order = match_nodes(
        node_points(fuse_element), kmv_to_fuse(node_points(kmv_element))
    )
    pts = random_points(kmv_ref)
    kmv_basis = kmv_element.tabulate(0, pts)[(0, 0, 0)]
    fuse_basis = fuse_element.tabulate(0, kmv_to_fuse(pts))[(0, 0, 0)][order]
    assert np.abs(fuse_basis - kmv_basis).max() < 1e-11
