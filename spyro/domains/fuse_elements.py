"""Mass-lumped tetrahedral elements defined with FUSE.

The elements are those of Geevers, Mulder and van der Vegt, *New higher-order
mass-lumped tetrahedral elements for wave propagation modelling*, SIAM J. Sci.
Comput. 40(5), A2830-A2857 (2018). Only the degree 3, 32 node element of their
Table 2 (ML3n32) is defined.

An element is described by data: its polynomial space, as a list of barycentric
monomials, and its node orbits with their quadrature weights. Another element,
such as ML4n65 (Table 3), is a new entry in ``_ELEMENTS``.

This module needs the FUSE-enabled FIAT, FInAT and Firedrake (see
``docker/Dockerfile.fuse``); check ``spyro.version_control.is_fuse_available()``
before importing it.
"""

from functools import cache
from itertools import combinations, product
from typing import NamedTuple

import finat
import numpy as np
from FIAT.polynomial_set import ONPolynomialSet, PolynomialSet, spanning_basis
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import Cell, cell_to_simplex
from finat.ufl import FuseElement
from fuse import (
    C3,
    DOF,
    S1,
    S2,
    Z4,
    DeltaPairing,
    DOFGenerator,
    ElementTriple,
    PointKernel,
    immerse,
    make_tetrahedron,
    tet_edges,
    tet_faces,
)
from fuse.cells import Point
from fuse.spaces.polynomial_spaces import P0, P1, PolynomialSpace

UFC_TETRAHEDRON_VOLUME = 1.0 / 6.0

Exponent = tuple[int, int, int, int]


class Orbit(NamedTuple):
    """One orbit of nodes of a mass-lumped tetrahedron.

    The orbit is written as in the paper: the point ``(a, 0, 0)``, ``(b, b, 0)``
    or ``(c, c, c)`` of the UFC reference tetrahedron and its images under the
    symmetries of the tetrahedron.

    Parameters
    ----------
    dimension : int
        Dimension of the entities the nodes lie in: 0 for vertices, 1 for
        edges, 2 for faces and 3 for the interior.
    parameter : float
        The coordinate ``a``, ``b`` or ``c`` of the orbit's representative
        point. Ignored for vertices.
    weight : float
        Quadrature weight of each node of the orbit on the UFC reference
        tetrahedron, whose volume is 1/6.
    """

    dimension: int
    parameter: float
    weight: float

    def barycentric(self) -> tuple[float, float, float, float]:
        """Return the barycentric coordinates of the representative point.

        Returns
        -------
        tuple of float
            The four barycentric coordinates, in decreasing order of the
            vertices they belong to: ``(1 - d*p, p, ..., p, 0, ..., 0)`` with
            ``d`` the orbit's dimension and ``p`` its parameter.
        """
        d, p = self.dimension, self.parameter
        if d == 0:
            return (1.0, 0.0, 0.0, 0.0)
        return (1.0 - d * p,) + (p,) * d + (0.0,) * (3 - d)


class MassLumpedTetrahedron(NamedTuple):
    """Data defining a mass-lumped tetrahedron.

    Parameters
    ----------
    name : str
        Name of the element. It is the ``repr`` of its polynomial space, so it
        also identifies the element in the UFL and Firedrake caches.
    exponents : tuple of tuple of int
        Barycentric monomials whose span is the polynomial space.
    subdegree : int
        Degree of the largest complete polynomial space contained in it.
    orbits : tuple of Orbit
        Node orbits and quadrature weights.
    """

    name: str
    exponents: tuple[Exponent, ...]
    subdegree: int
    orbits: tuple[Orbit, ...]


def _monomials(degree: int) -> tuple[Exponent, ...]:
    """Return the barycentric monomials of a given degree on a tetrahedron.

    Parameters
    ----------
    degree : int
        Total degree of the monomials.

    Returns
    -------
    tuple of tuple of int
        Every exponent ``alpha`` of four non-negative integers with
        ``sum(alpha) == degree``. Their span is the space of polynomials of
        degree at most ``degree``.
    """
    return tuple(e for e in product(range(degree + 1), repeat=4) if sum(e) == degree)


def _products(*factors: tuple[Exponent, ...]) -> tuple[Exponent, ...]:
    """Return every product of one monomial from each factor.

    Parameters
    ----------
    *factors : tuple of tuple of int
        Sets of barycentric monomials.

    Returns
    -------
    tuple of tuple of int
        The exponents of the products, one for each choice of a monomial
        from every factor.
    """
    return tuple(tuple(map(sum, zip(*choice))) for choice in product(*factors))


# The face bubbles lambda_i lambda_j lambda_k and the element bubble
# lambda_0 lambda_1 lambda_2 lambda_3.
FACE_BUBBLES = tuple(
    tuple(int(i in face) for i in range(4)) for face in combinations(range(4), 3)
)
ELEMENT_BUBBLE = ((1, 1, 1, 1),)

_SQRT2 = np.sqrt(2.0)

_ELEMENTS = {
    # Geevers et al. (2018), Table 2: U = P3 + B_F P1 + B_T P1.
    3: MassLumpedTetrahedron(
        name="ML3n32",
        exponents=_monomials(3)
        + _products(FACE_BUBBLES, _monomials(1))
        + _products(ELEMENT_BUBBLE, _monomials(1)),
        subdegree=3,
        orbits=(
            Orbit(0, 0.0, (41 - 9 * _SQRT2) / 41160),
            Orbit(1, (3 - np.sqrt(3 * (_SQRT2 - 1))) / 6, (8 + 9 * _SQRT2) / 13720),
            Orbit(2, (4 - _SQRT2) / 12, (10 - _SQRT2) / 1715),
            Orbit(3, 1 / 6, 3 / 140),
        ),
    ),
}


class BarycentricMonomialSpace(PolynomialSpace):
    """The span of a set of barycentric monomials on a simplex.

    FUSE's ``ConstructedPolynomialSpace`` cannot weight a scalar space by a
    polynomial such as a bubble, so the mass-lumped spaces are built here.

    Parameters
    ----------
    name : str
        Name of the space, returned by ``repr``. FUSE puts it in the ``repr``
        of the element, which UFL and Firedrake use as a cache key, so it must
        be unique to the space.
    exponents : tuple of tuple of int
        Exponents of the barycentric monomials that span the space.
    subdegree : int
        Degree of the largest complete polynomial space contained in it.
    """

    def __init__(
        self, name: str, exponents: tuple[Exponent, ...], subdegree: int
    ) -> None:
        self.name = name
        self.exponents = exponents
        super().__init__(max(map(sum, exponents)), contains=subdegree)

    def to_ON_polynomial_set(
        self, ref_el: Cell | Point, k: int | None = None
    ) -> PolynomialSet:
        """Return an orthonormal basis of the space on a reference cell.

        Each monomial is projected onto the orthonormal polynomials of the
        space's maximum degree, with a quadrature rule exact for the
        products, so the projection is exact.

        Parameters
        ----------
        ref_el : FIAT.reference_element.Cell or fuse.cells.Point
            The reference cell, as a FIAT cell or a FUSE cell.
        k : int, optional
            Unused; accepted for compatibility with ``PolynomialSpace``.

        Returns
        -------
        FIAT.polynomial_set.PolynomialSet
            An orthonormal basis of the space.
        """
        if not isinstance(ref_el, Cell):
            ref_el = ref_el.to_fiat()
        ref_el = cell_to_simplex(ref_el)
        sd = ref_el.get_spatial_dimension()
        degree = self.maxdegree

        on_set = ONPolynomialSet(ref_el, degree, scale="orthonormal")
        quadrature = create_quadrature(ref_el, 2 * degree)
        points, weights = quadrature.get_points(), quadrature.get_weights()
        lam = np.asarray(ref_el.compute_barycentric_coordinates(points))
        monomials = np.array(
            [np.prod(lam ** np.array(e), axis=1) for e in self.exponents]
        )
        on_at_points = on_set.tabulate(points)[(0,) * sd]
        coeffs = spanning_basis((monomials * weights) @ on_at_points.T)
        return PolynomialSet(ref_el, degree, degree, on_set.get_expansion_set(), coeffs)

    def __repr__(self) -> str:
        """Return the name of the space.

        Returns
        -------
        str
            The name given to the constructor.
        """
        return self.name

    def __eq__(self, other: object) -> bool:
        """Compare two spaces by name and monomials.

        Parameters
        ----------
        other : object
            The object to compare with.

        Returns
        -------
        bool
            True when ``other`` is a ``BarycentricMonomialSpace`` with the same
            name, monomials and subdegree.
        """
        return (
            isinstance(other, BarycentricMonomialSpace)
            and self.name == other.name
            and self.exponents == other.exponents
            and self.contains == other.contains
        )

    def __hash__(self) -> int:
        """Hash the name and monomials.

        Returns
        -------
        int
            The hash.
        """
        return hash((self.name, self.exponents, self.contains))


def _orbit_generator(tetra: Point, orbit: Orbit) -> DOFGenerator:
    """Build the FUSE generator of the point evaluations of one orbit.

    Parameters
    ----------
    tetra : fuse.cells.Point
        The FUSE tetrahedron.
    orbit : Orbit
        The orbit.

    Returns
    -------
    fuse.DOFGenerator
        Generator of one point evaluation for each node of the orbit.

    Raises
    ------
    ValueError
        If the orbit's dimension is not 0, 1, 2 or 3.
    """
    p = orbit.parameter
    if orbit.dimension == 0:
        vertex = tetra.vertices()[0]
        dofs = [DOF(DeltaPairing(), PointKernel(()))]
        triple = ElementTriple(vertex, (P0, "C0"), DOFGenerator(dofs, S1))
        return DOFGenerator([immerse(tetra, triple)], Z4)
    if orbit.dimension == 1:
        # FUSE edges run over [-1, 1], from the first vertex to the second.
        edge = tetra.edges()[0]
        dofs = [DOF(DeltaPairing(), PointKernel((2 * p - 1,)))]
        triple = ElementTriple(edge, (P1, "C0"), DOFGenerator(dofs, S2))
        return DOFGenerator([immerse(tetra, triple)], tet_edges)
    if orbit.dimension == 2:
        face = tetra.d_entities(2)[0]
        verts = np.array(face.ordered_vertex_coords())
        point = (1 - 2 * p) * verts[0] + p * (verts[1] + verts[2])
        dofs = [DOF(DeltaPairing(), PointKernel(tuple(point)))]
        triple = ElementTriple(face, (P1, "C0"), DOFGenerator(dofs, C3))
        return DOFGenerator([immerse(tetra, triple)], tet_faces)
    if orbit.dimension == 3:
        verts = np.array(tetra.ordered_vertex_coords())
        point = (1 - 3 * p) * verts[0] + p * (verts[1] + verts[2] + verts[3])
        return DOFGenerator([DOF(DeltaPairing(), PointKernel(tuple(point)))], Z4)
    raise ValueError(f"Orbit dimension must be 0, 1, 2 or 3, not {orbit.dimension}")


def _element_data(degree: int) -> MassLumpedTetrahedron:
    """Return the data of the mass-lumped tetrahedron of a given degree.

    Parameters
    ----------
    degree : int
        Polynomial degree of the element.

    Returns
    -------
    MassLumpedTetrahedron
        The element's data.

    Raises
    ------
    NotImplementedError
        If no element of this degree is defined.
    """
    try:
        return _ELEMENTS[degree]
    except KeyError:
        raise NotImplementedError(
            f"No FUSE mass-lumped tetrahedron of degree {degree}; "
            f"available degrees: {sorted(_ELEMENTS)}"
        ) from None


@cache
def mass_lumped_tetrahedron_triple(degree: int = 3) -> ElementTriple:
    """Build the FUSE triple of a mass-lumped tetrahedron.

    The triple is defined on FUSE's reference tetrahedron
    (``fuse.make_tetrahedron()``), a regular tetrahedron with edges of length
    2, not on the UFC tetrahedron.

    Parameters
    ----------
    degree : int, optional
        Polynomial degree of the element. Default is 3 (ML3n32).

    Returns
    -------
    fuse.ElementTriple
        The element. It is cached, as building it is expensive.
    """
    data = _element_data(degree)
    tetra = make_tetrahedron()
    space = BarycentricMonomialSpace(data.name, data.exponents, data.subdegree)
    generators = [_orbit_generator(tetra, orbit) for orbit in data.orbits]
    return ElementTriple(tetra, (space, "C0"), generators)


@cache
def mass_lumped_tetrahedron_element(degree: int = 3) -> FuseElement:
    """Return the UFL element of a FUSE mass-lumped tetrahedron.

    Function spaces of this element need a mesh built with
    ``cell_backend=CellBackend.FUSE``.

    Parameters
    ----------
    degree : int, optional
        Polynomial degree of the element. Default is 3 (ML3n32).

    Returns
    -------
    finat.ufl.FuseElement
        The element.
    """
    return mass_lumped_tetrahedron_triple(degree).to_ufl()


@cache
def mass_lumped_tetrahedron_quadrature(
    degree: int = 3,
) -> finat.quadrature.QuadratureRule:
    """Return the lumping quadrature rule of a FUSE mass-lumped tetrahedron.

    The points are the element's nodes, in the element's node order, on the
    FUSE reference tetrahedron. Each weight is the paper's weight on the UFC
    tetrahedron scaled by the ratio of the two cell volumes.

    Parameters
    ----------
    degree : int, optional
        Polynomial degree of the element. Default is 3 (ML3n32).

    Returns
    -------
    finat.quadrature.QuadratureRule
        The quadrature rule.

    Raises
    ------
    ValueError
        If a node does not belong to exactly one orbit of the element's data.
    """
    data = _element_data(degree)
    element = mass_lumped_tetrahedron_triple(degree).to_fiat()
    ref_el = element.get_reference_element()
    points = np.array(
        [next(iter(node.get_point_dict())) for node in element.dual_basis()]
    )
    scale = ref_el.volume() / UFC_TETRAHEDRON_VOLUME

    # A node's orbit is identified by its sorted barycentric coordinates.
    nodes = np.sort(ref_el.compute_barycentric_coordinates(points), axis=1)
    orbits = np.sort([orbit.barycentric() for orbit in data.orbits], axis=1)
    weights = []
    for node in nodes:
        matches = np.flatnonzero(np.isclose(orbits, node, atol=1e-12).all(axis=1))
        if len(matches) != 1:
            raise ValueError(f"Node {node} matches {len(matches)} orbits, not 1")
        weights.append(data.orbits[matches[0]].weight * scale)

    return finat.quadrature.QuadratureRule(
        finat.point_set.PointSet(points), np.array(weights), ref_el=ref_el
    )
