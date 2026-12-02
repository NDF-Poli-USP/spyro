r"""Permutation-invariant trial space of the tetrahedral KMV element of degree 3.

The mass-lumped tetrahedral element of degree 3 of Chin-Joe-Kong, Mulder and
van Veldhuizen [1]_ enriches the cubic polynomials with face and cell
bubbles,

.. math::

    U = P_3 \oplus \bigoplus_F b_F \operatorname{span}\{\lambda_i - \lambda_j
        : i, j \in F\} \oplus b_K P_1,

where :math:`b_F` is the cubic bubble of face :math:`F`, :math:`b_K` the
quartic bubble of the cell and :math:`\lambda_i` the barycentric coordinates:
:math:`20 + 4 \times 2 + 4 = 32` functions, interpolated at the 32 points of
the KMV quadrature rule. FIAT builds the space from its hierarchical
("bubble") expansion set, taking the first bubbles of each entity. That
subspace depends on the order of the vertices of the reference cell: mapping
a nodal basis function by a permutation of the vertices does not give the
basis function of the permuted node (:func:`symmetry_error` measures 1.16 for
the FIAT of Firedrake 2026.11). The face and cell spaces above are invariant
under any permutation, so their nodal basis is too.

:func:`install` measures the error of the installed FIAT and, only if it
fails, makes FIAT build :func:`invariant_space` for tetrahedra of degree 3;
every other KMV element is left alone. spyro installs it when it is imported,
before any element is created.

.. warning::

    The degrees of freedom, the quadrature and the UFL element are unchanged,
    so a form compiled with FIAT's space and one compiled with the invariant
    space have the same signature, and Firedrake's disk cache of TSFC kernels
    cannot tell them apart. A kernel compiled by a process without the
    correction (spyro before this module, or Firedrake alone) is silently
    reused by one with it. On the homogeneous test of the article, spyro's
    KMV3 traces then missed the analytic solution by 156%, 12% and 11% at
    :math:`C = 2, 3, 4` instead of 21.5%, 5.6% and 1.8%. Run tetrahedral
    KMV3 work with a kernel cache that never held such kernels: a fresh
    ``FIREDRAKE_TSFC_KERNEL_CACHE_DIR``, or one cleared with
    ``firedrake-clean``.

References
----------
.. [1] Chin-Joe-Kong, M. J. S., Mulder, W. A., & van Veldhuizen, M. (1999).
       Higher-order triangular and tetrahedral finite elements with mass
       lumping for solving the wave equation. Journal of Engineering
       Mathematics 35, 405-426. DOI: 10.1023/A:1004420829610
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import FIAT.kong_mulder_veldhuizen as fiat_kmv
import numpy as np
from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import ONPolynomialSet, PolynomialSet
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import TETRAHEDRON, Cell, UFCTetrahedron

__all__ = ["KMV3Report", "install", "invariant_space", "symmetry_error"]

#: Largest symmetry error of a basis taken as invariant.
TOLERANCE = 1e-10


@dataclass(frozen=True)
class KMV3Report:
    """Outcome of :func:`install`.

    Parameters
    ----------
    original_symmetry_error : float
        :func:`symmetry_error` of the KMV3 tetrahedron of the installed FIAT.
    corrected_symmetry_error : float
        The same error after :func:`install`.
    correction_applied : bool
        Whether FIAT now builds :func:`invariant_space` for that element.
    """

    original_symmetry_error: float
    corrected_symmetry_error: float
    correction_applied: bool


def _barycentric_coordinates(ref_el: Cell, points: np.ndarray) -> np.ndarray:
    r"""Barycentric coordinates of points of an affine tetrahedron.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        The tetrahedron.
    points : numpy.ndarray
        Points, shape ``(n, 3)``.

    Returns
    -------
    numpy.ndarray
        :math:`\lambda_0, \ldots, \lambda_3` at the points, shape ``(n, 4)``.
    """
    vertices = np.array(ref_el.get_vertices())
    system = np.vstack([vertices.T, np.ones(4)])
    return np.linalg.solve(system, np.vstack([points.T, np.ones(len(points))])).T


def _spanning_functions(lam: np.ndarray) -> np.ndarray:
    r"""Values of the 32 functions that span the invariant space.

    Parameters
    ----------
    lam : numpy.ndarray
        Barycentric coordinates of the points, shape ``(n, 4)``.

    Returns
    -------
    numpy.ndarray
        Monomials of degree up to 3 in :math:`\lambda_1, \lambda_2,
        \lambda_3` (20), :math:`b_F (\lambda_{f_0} - \lambda_{f_k})` for
        :math:`k = 1, 2` on each face (8) and :math:`b_K \lambda_i` (4), shape
        ``(32, n)``.
    """
    x, y, z = lam[:, 1:].T
    values = [
        x**a * y**b * z ** (total - a - b)
        for total in range(4)
        for a in range(total + 1)
        for b in range(total - a + 1)
    ]
    for excluded in range(4):
        face = [j for j in range(4) if j != excluded]
        bubble = np.prod(lam[:, face], axis=1)
        values += [bubble * (lam[:, face[0]] - lam[:, face[k]]) for k in (1, 2)]
    cell = np.prod(lam, axis=1)
    values += [cell * lam[:, j] for j in range(4)]
    return np.array(values)


def invariant_space(ref_el: Cell) -> PolynomialSet:
    """Permutation-invariant trial space of the KMV3 tetrahedron.

    The 32 spanning functions of the module docstring, expressed in FIAT's
    orthonormal expansion of degree 5 by an :math:`L^2` projection that is
    exact (a quadrature of degree 12 integrates the products), then
    orthonormalized.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Affine tetrahedron.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        The space, of dimension 32 and degree 5.

    Raises
    ------
    RuntimeError
        If the 32 functions are not linearly independent.
    """
    expansion = ONPolynomialSet(ref_el, 5)
    rule = create_quadrature(ref_el, 12)
    points = np.asarray(rule.get_points())
    weights = np.asarray(rule.get_weights())
    values = _spanning_functions(_barycentric_coordinates(ref_el, points))
    basis = expansion.tabulate(points)[(0, 0, 0)]
    gram = (basis * weights) @ basis.T
    coefficients = np.linalg.solve(gram, (basis * weights) @ values.T).T
    _, singular, rows = np.linalg.svd(coefficients, full_matrices=False)
    if singular[-1] <= 1e-7 * singular[0]:
        raise RuntimeError("The KMV3 spanning functions are linearly dependent.")
    return PolynomialSet(ref_el, 5, 5, expansion.get_expansion_set(), rows)


def symmetry_error(element: CiarletElement) -> float:
    r"""Departure of a tetrahedral nodal basis from permutation invariance.

    For each of the 24 affine maps :math:`A` that permute the vertices of the
    reference tetrahedron, the nodes are mapped onto nodes, :math:`A x_i =
    x_{\sigma(i)}`, and an invariant nodal basis satisfies :math:`\phi_i
    \circ A^{-1} = \phi_{\sigma(i)}`. Both sides are compared at one interior
    point.

    Parameters
    ----------
    element : FIAT.finite_element.CiarletElement
        Nodal element on a tetrahedron, with point-evaluation nodes.

    Returns
    -------
    float
        :math:`\max_A \max_i |\phi_i(A^{-1} p) - \phi_{\sigma(i)}(p)|`.

    Raises
    ------
    ValueError
        If a permutation does not map the nodes onto nodes.
    """
    nodes = np.array([next(iter(node.pt_dict)) for node in element.dual.nodes])
    vertices = np.array(element.get_reference_element().get_vertices())
    edges = vertices[1:] - vertices[0]
    point = vertices[0] + np.array([0.12, 0.24, 0.15]) @ edges
    reference = element.tabulate(0, [point])[(0, 0, 0)][:, 0]
    local = np.linalg.solve(edges.T, (nodes - vertices[0]).T).T
    errors = []
    for permutation in itertools.permutations(range(4)):
        permuted = vertices[list(permutation)]
        permuted_edges = permuted[1:] - permuted[0]
        mapped = permuted[0] + local @ permuted_edges
        distance = np.linalg.norm(mapped[:, None, :] - nodes[None, :, :], axis=2)
        image = np.argmin(distance, axis=1)
        if np.max(distance[np.arange(len(nodes)), image]) > TOLERANCE:
            raise ValueError("A vertex permutation does not map nodes onto nodes.")
        preimage = (
            vertices[0] + np.linalg.solve(permuted_edges.T, point - permuted[0]) @ edges
        )
        values = element.tabulate(0, [preimage])[(0, 0, 0)][:, 0]
        restored = np.empty_like(values)
        restored[image] = values
        errors.append(float(np.max(np.abs(restored - reference))))
    return max(errors)


@functools.cache
def install() -> KMV3Report:
    """Make FIAT build the invariant KMV3 tetrahedron, if it does not already.

    Only the trial space of tetrahedra of degree 3 is replaced, and only when
    the installed one fails :func:`symmetry_error`. The call is idempotent:
    later calls return the first report.

    Returns
    -------
    KMV3Report
        Symmetry errors before and after, and whether the space was
        replaced.

    Raises
    ------
    RuntimeError
        If the element is still not invariant afterwards.
    """
    reference = UFCTetrahedron()
    before = symmetry_error(fiat_kmv.KongMulderVeldhuizen(reference, 3))
    applied = before > TOLERANCE
    if applied:
        original = fiat_kmv.KongMulderVeldhuizenSpace

        def space(ref_el: Cell, degree: int) -> PolynomialSet:
            """KMV trial space, invariant for tetrahedra of degree 3.

            Parameters
            ----------
            ref_el : FIAT.reference_element.Cell
                Reference cell.
            degree : int
                Degree of the element.

            Returns
            -------
            FIAT.polynomial_set.PolynomialSet
                :func:`invariant_space` on a tetrahedron of degree 3, FIAT's
                own space otherwise.
            """
            if (
                ref_el.shape == TETRAHEDRON
                and degree == 3
                and not ref_el.is_macrocell()
            ):
                return invariant_space(ref_el)
            return original(ref_el, degree)

        fiat_kmv.KongMulderVeldhuizenSpace = space
    after = symmetry_error(fiat_kmv.KongMulderVeldhuizen(reference, 3))
    if after > TOLERANCE:
        raise RuntimeError(
            f"The KMV3 tetrahedron is not invariant (symmetry error {after})."
        )
    return KMV3Report(before, after, applied)
