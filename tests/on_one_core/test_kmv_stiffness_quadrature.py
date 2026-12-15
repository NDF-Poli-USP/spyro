"""Tests of the stiffness quadrature rules of the KMV tetrahedra."""

import itertools

import firedrake as fire
import numpy as np
import pytest
from FIAT.kong_mulder_veldhuizen import KongMulderVeldhuizen
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import ufc_simplex

from spyro.domains.quadrature import (
    kmv_tetrahedron_stiffness_points_and_weights,
    kmv_tetrahedron_stiffness_rule,
    quadrature_rules,
)

NUM_POINTS = {2: 14, 3: 21, 4: 60}
FIRST_DERIVATIVES = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

# Degrees of the FIAT KMV tetrahedron. The FIAT of the Firedrake release builds a
# degree-3 space whose face traces have degree 5, so it is not the space of Geevers,
# Mulder and van der Vegt (2019), and has no degree-4 tetrahedron. The marks are not
# strict, so the tests pass once a FIAT release with both elements is installed.
FIAT_KMV_DEGREES = [
    2,
    pytest.param(
        3,
        marks=pytest.mark.xfail(
            reason="Released FIAT KMV tetrahedron of degree 3 has the wrong space"
        ),
    ),
    pytest.param(
        4,
        marks=pytest.mark.xfail(
            raises=NotImplementedError,
            reason="Released FIAT has no KMV tetrahedron of degree 4",
        ),
    ),
]


def kmv_element(degree: int) -> KongMulderVeldhuizen:
    """Return the FIAT KMV tetrahedron.

    Parameters
    ----------
    degree : int
        Degree of the KMV tetrahedron.

    Returns
    -------
    FIAT.kong_mulder_veldhuizen.KongMulderVeldhuizen
        The KMV tetrahedron of the given degree.
    """
    return KongMulderVeldhuizen(ufc_simplex(3), degree)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_rule_points_and_weights(degree: int) -> None:
    """Each rule has the published size, positive weights and points in the cell."""
    points, weights = kmv_tetrahedron_stiffness_points_and_weights(degree)
    assert len(weights) == len(points) == NUM_POINTS[degree]
    assert len(np.unique(points.round(12), axis=0)) == NUM_POINTS[degree]
    assert np.all(weights > 0)
    assert np.isclose(weights.sum(), 1 / 6, rtol=1e-14, atol=0)
    assert np.all(points >= 0) and np.all(points.sum(axis=1) <= 1)


@pytest.mark.parametrize("degree", FIAT_KMV_DEGREES)
def test_rule_is_exact_on_stiffness_space(degree: int) -> None:
    """Each rule integrates P_(degree-1) times the KMV derivatives exactly."""
    element = kmv_element(degree)
    points, weights = kmv_tetrahedron_stiffness_points_and_weights(degree)
    reference = create_quadrature(ufc_simplex(3), 24)
    monomial_exponents = [
        alpha
        for total in range(degree)
        for alpha in itertools.product(range(total + 1), repeat=3)
        if sum(alpha) == total
    ]

    def integrands(x: np.ndarray) -> np.ndarray:
        """Return the products of the monomials and KMV derivatives at points.

        Parameters
        ----------
        x : numpy.ndarray
            Points of shape ``(n, 3)``.

        Returns
        -------
        numpy.ndarray
            Values of shape ``(monomials, 3 * basis functions, n)``.
        """
        tabulation = element.tabulate(1, x)
        derivatives = np.vstack([tabulation[alpha] for alpha in FIRST_DERIVATIVES])
        monomials = np.array(
            [np.prod(x ** np.array(alpha), axis=1) for alpha in monomial_exponents]
        )
        return np.einsum("ip,jp->ijp", monomials, derivatives)

    exact = integrands(reference.get_points()) @ reference.get_weights()
    approximate = integrands(points) @ weights
    assert np.allclose(approximate, exact, rtol=0, atol=1e-13 * np.abs(exact).max())


@pytest.mark.parametrize("degree", FIAT_KMV_DEGREES)
def test_rule_is_spurious_free(degree: int) -> None:
    """Only the constants have a zero gradient at all the points of each rule."""
    element = kmv_element(degree)
    points, _ = kmv_tetrahedron_stiffness_points_and_weights(degree)
    tabulation = element.tabulate(1, points)
    gradients = np.vstack([tabulation[alpha].T for alpha in FIRST_DERIVATIVES])
    rank = np.linalg.matrix_rank(gradients, tol=1e-10)
    assert rank == element.space_dimension() - 1


def test_unsupported_degree_raises() -> None:
    """A degree without a published rule is rejected."""
    with pytest.raises(ValueError):
        kmv_tetrahedron_stiffness_rule(5)


def test_quadrature_rules_select_stiffness_rule() -> None:
    """KMV tetrahedra use the stiffness rule and KMV triangles the KMV rule."""
    tetrahedra = fire.FunctionSpace(fire.UnitCubeMesh(1, 1, 1), "KMV", 3)
    qr_x, qr_k, _ = quadrature_rules(tetrahedra)
    assert qr_x == {"scheme": "KMV", "degree": 3}
    assert len(qr_k["scheme"].point_set.points) == NUM_POINTS[3]

    triangles = fire.FunctionSpace(fire.UnitSquareMesh(1, 1), "KMV", 3)
    qr_x, qr_k, _ = quadrature_rules(triangles)
    assert qr_k == qr_x == {"scheme": "KMV", "degree": 3}
