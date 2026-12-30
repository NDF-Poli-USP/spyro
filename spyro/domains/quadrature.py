"""Quadrature rule builders for supported finite-element families."""

import itertools

import FIAT
import finat
import numpy as np
from firedrake import (
    triangle,
    tetrahedron,
    quadrilateral,
    hexahedron,
    TensorProductCell,
    interval,
)

from ..version_control import topological_dimension


def quadrature_rules(V):
    """Select quadrature rules for supported element families.

    Supports Gauss-Lobatto-Legendre, Gauss-Legendre, and KMV schemes.

    Parameters
    ----------
    V : Firedrake FunctionSpace
        Function space to be used in the quadrature rule.

    Returns
    -------
    qr_x : dict
        Measure keyword arguments of the quadrature rule for the spatial domain.
    qr_k : dict
        Measure keyword arguments of the quadrature rule for the stiffness
        matrix. On KMV triangles and tetrahedra of degrees 2 to 4 this is the
        rule of :func:`kmv_stiffness_rule`; on other KMV cells it is ``qr_x``.
    qr_s : dict
        Measure keyword arguments of the quadrature rule for the boundary of
        the spatial domain.
    """
    cell_geometry = V.mesh().ufl_cell()

    # Getting method, this returns the names used in Firedrake and UFL
    # current implementation supports 'Lagrange' ('CG'),
    # 'Kong-Mulder-Veldhuizen' ('KMV'), 'Discontinuous Lagrange' ('DG'),
    # 'DQ' ('DG' with quads).

    # Dealing with mixed function spaces
    family = set(V_.ufl_element().family() for V_ in V)
    degree = max(V_.ufl_element().degree() for V_ in V)
    try:
        degree = max(degree)
    except TypeError:
        pass

    if cell_geometry in {triangle, tetrahedron} and family <= {
        "Lagrange",
        "Discontinuous Lagrange",
    }:
        qr_x = {}
        qr_s = {}
        qr_k = {}
    elif family == {"Kong-Mulder-Veldhuizen"}:
        qr_x = {"scheme": "KMV", "degree": degree}
        qr_s = {}
        dimension = topological_dimension(cell_geometry)
        if degree in KMV_STIFFNESS_ORBITS.get(dimension, {}):
            qr_k = {"scheme": kmv_stiffness_rule(dimension, degree)}
        else:
            qr_k = qr_x
    elif cell_geometry in {
        quadrilateral,
        hexahedron,
        TensorProductCell(quadrilateral, interval),
    } and family <= {"Q", "DQ", "TensorProductElement"}:
        dimension = cell_geometry._tdim
        # In this case, for the spectral element method we use GLL quadrature
        qr_x_rule = gauss_lobatto_legendre_cube_rule(dimension=dimension, degree=degree)
        qr_s_rule = gauss_lobatto_legendre_cube_rule(
            dimension=(dimension - 1), degree=degree
        )
        # Convert to dictionary format for consistent interface
        qr_x = {"scheme": qr_x_rule}
        qr_k = {"scheme": qr_x_rule}
        qr_s = {"scheme": qr_s_rule}
    else:
        print(f"Cell geometry: {cell_geometry}", flush=True)
        print(f"Family: {family}", flush=True)
        raise ValueError("Unrecognized quadrature scheme")
    return qr_x, qr_k, qr_s


# Stiffness quadrature rules of the KMV simplices, indexed by the dimension and the
# degree of the cell. Each entry is an orbit of points under the symmetries of the
# simplex: its type (see :func:`simplex_orbit`), its weight and its parameters.
# Triangles of degrees 2, 3 and 4 (7, 12 and 18 nodes): rules s2opt, s1 and s2opt of
# Tables 2, 3 and 4 of Mulder (2026). Tetrahedra of degrees 2, 3 and 4 (15, 32 and 65
# nodes): Tables 3, 4 and 6 of Geevers, Mulder and van der Vegt (2019).
KMV_STIFFNESS_ORBITS = {
    2: {
        2: (
            ("[2,1]", 0.0549758718276609338191632, (0.0915762135097707434595715,)),
            ("[2,1]", 0.111690794839005732847504, (0.445948490915964886318329,)),
        ),
        3: (
            ("[3]", 0.1125, ()),
            ("[2,1]", 0.0629695902724135762978420, (0.101286507323456338800987,)),
            ("[2,1]", 0.0661970763942530903688247, (0.470142064105115089770441,)),
        ),
        4: (
            ("[2,1]", 0.00598871750086874787313223, (0.0248873175547711681618438,)),
            ("[2,1]", 0.0645271001594989722247439, (0.240852354623800158854260,)),
            ("[2,1]", 0.0399437127829381765035879, (0.474313723462548969585082,)),
            (
                "[1,1,1]",
                0.0281035681116803850326013,
                (0.0457724799258222965927693, 0.764938750987214477570869),
            ),
        ),
    },
    3: {
        2: (
            ("[3,1]", 0.01224884051939366, (0.09273525031089123,)),
            ("[3,1]", 0.01878132095300264, (0.3108859192633006,)),
            ("[2,2]", 0.007091003462846911, (0.04550370412564965,)),
        ),
        3: (
            ("[3,1]", 0.008382813462606309, (0.08360982293995379,)),
            ("[3,1]", 0.01062803097330636, (0.3195556046935656,)),
            (
                "[2,1,1]",
                0.005973459577178217,
                (0.06366100187501753, 0.3362519222398494),
            ),
            ("[4]", 0.01894177399687740, ()),
        ),
        4: (
            ("[3,1]", 0.001137453809249273, (0.04091036488546224,)),
            ("[3,1]", 0.006907244220995018, (0.1942594527940223,)),
            ("[3,1]", 0.004458749819772567, (0.3166409312612929,)),
            ("[2,2]", 0.001389883779363477, (0.02776256108257648,)),
            ("[2,2]", 0.004236295194116969, (0.1022199785693040,)),
            (
                "[2,1,1]",
                0.001788418107829456,
                (0.03511432271187172, 0.2097218125202450),
            ),
            (
                "[2,1,1]",
                0.003642034272731381,
                (0.1790174868402900, 0.03980830656880513),
            ),
            (
                "[2,1,1]",
                0.001477531071582210,
                (0.4192720711456938, 0.008950317872961031),
            ),
        ),
    },
}


def simplex_orbit(
    orbit_type: str, parameters: tuple[float, ...]
) -> list[tuple[float, ...]]:
    """Return the points of an orbit under the symmetries of a reference simplex.

    An orbit of type ``[n1,...,nk]``, with ``n1 + ... + nk`` the number of vertices
    of the simplex, is generated by the point whose barycentric coordinates are
    ``a1`` repeated ``n1`` times up to ``ak`` repeated ``nk`` times. The parameters
    are ``a1`` to ``a(k-1)``, and ``ak`` follows from the barycentric coordinates
    summing to one. This is the notation of Mulder (2026), Section 2.2, and of
    Geevers, Mulder and van der Vegt (2019), Table 2.

    Parameters
    ----------
    orbit_type : str
        Orbit type, such as ``"[3]"``, ``"[2,1]"`` or ``"[1,1,1]"`` on the triangle
        and ``"[4]"``, ``"[3,1]"``, ``"[2,2]"`` or ``"[2,1,1]"`` on the
        tetrahedron.
    parameters : tuple of float
        The barycentric coordinates ``a1`` to ``a(k-1)`` of the generator.

    Returns
    -------
    list of tuple of float
        Distinct points of the orbit in the coordinates of the reference simplex
        with vertices at the origin and the unit vectors, sorted.

    Raises
    ------
    ValueError
        If ``orbit_type`` is malformed or does not match the number of
        ``parameters``.
    """
    multiplicities = [int(n) for n in orbit_type.strip("[]").split(",")]
    if len(parameters) != len(multiplicities) - 1:
        raise ValueError(
            f"Orbit type {orbit_type!r} needs {len(multiplicities) - 1} parameters"
        )
    last = 1 - sum(n * a for n, a in zip(multiplicities, parameters))
    values = (*parameters, last / multiplicities[-1])
    barycentric = [a for n, a in zip(multiplicities, values) for _ in range(n)]
    # The last barycentric coordinates are the reference coordinates
    return sorted({b[1:] for b in itertools.permutations(barycentric)})


def kmv_stiffness_points_and_weights(
    dimension: int, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points and weights of the stiffness rule of a KMV simplex.

    The rules of Mulder [1]_ for the triangle and of Geevers, Mulder and van der
    Vegt [2]_ for the tetrahedron are exact for the products of the polynomials of
    degree ``degree - 1`` with the derivatives of the KMV space, have positive
    weights and are free of spurious modes. These conditions give the optimal
    convergence rate, with fewer points than the KMV rule of the mass matrix.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex: 2 for the triangle, 3 for the tetrahedron.
    degree : int
        Degree of the KMV simplex: 2, 3 or 4.

    Returns
    -------
    points : numpy.ndarray
        The 6, 7 or 15 points on the reference triangle, or the 14, 21 or 60
        points on the reference tetrahedron, of shape ``(n, dimension)``.
    weights : numpy.ndarray
        The weights of the points, of shape ``(n,)``.

    Raises
    ------
    ValueError
        If no stiffness rule is available for ``dimension`` and ``degree``.

    References
    ----------
    .. [1] W. A. Mulder, "Quadrature rules for the mass and stiffness matrices of
       finite elements for the wave equation on the 2-, 3- and 4-simplex", 2026,
       arXiv:2607.04995.
    .. [2] S. Geevers, W. A. Mulder and J. J. W. van der Vegt, "Efficient quadrature
       rules for computing the stiffness matrices of mass-lumped tetrahedral
       elements for linear wave problems", SIAM J. Sci. Comput., 2019,
       doi:10.1137/18M1198557.
    """
    orbits = KMV_STIFFNESS_ORBITS.get(dimension, {})
    if degree not in orbits:
        raise ValueError(
            f"No KMV stiffness rule of degree {degree} in dimension {dimension}"
        )
    points = []
    weights = []
    for orbit_type, weight, parameters in orbits[degree]:
        orbit = simplex_orbit(orbit_type, parameters)
        points.extend(orbit)
        weights.extend([weight] * len(orbit))
    return np.asarray(points), np.asarray(weights)


def kmv_stiffness_rule(dimension: int, degree: int) -> finat.quadrature.QuadratureRule:
    """Return the stiffness quadrature rule of a KMV simplex.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex: 2 for the triangle, 3 for the tetrahedron.
    degree : int
        Degree of the KMV simplex: 2, 3 or 4.

    Returns
    -------
    finat.quadrature.QuadratureRule
        The rule of :func:`kmv_stiffness_points_and_weights`.

    Raises
    ------
    ValueError
        If no stiffness rule is available for ``dimension`` and ``degree``.
    """
    points, weights = kmv_stiffness_points_and_weights(dimension, degree)
    return finat.quadrature.QuadratureRule(finat.point_set.PointSet(points), weights)


def kmv_facet_points_and_weights(
    dimension: int, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points and weights of the lumped facet rule of a KMV simplex.

    The points are the nodes of the KMV simplex on a facet, and the weight of each
    point is the integral over the facet of the basis function of its node. The
    boundary mass matrix integrated with this rule is the row-sum lumped boundary
    mass matrix: it is diagonal, as the KMV mass matrix of the cell.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex: 2 for the triangle, 3 for the tetrahedron.
    degree : int
        Degree of the KMV simplex.

    Returns
    -------
    points : numpy.ndarray
        The nodes on the reference facet, of shape ``(n, dimension - 1)``.
    weights : numpy.ndarray
        The weights of the points, of shape ``(n,)``.

    Notes
    -----
    The nodes are those of the facet opposite the last vertex of the reference
    simplex, where the last coordinate vanishes, so the other coordinates are
    those of the reference facet. The node set is invariant under the symmetries
    of the facet, so the rule does not depend on the facet orientation.
    """
    cell = FIAT.ufc_simplex(dimension)
    element = FIAT.KongMulderVeldhuizen(cell, degree)
    nodes = np.array([next(iter(ell.get_point_dict())) for ell in element.dual_basis()])
    on_facet = np.isclose(nodes[:, -1], 0.0, rtol=0, atol=1e-12)
    # The basis functions have the embedded degree of the element on the facet
    facet_rule = FIAT.create_quadrature(
        FIAT.ufc_simplex(dimension - 1), element.degree()
    )
    facet_points = facet_rule.get_points()
    cell_points = np.hstack([facet_points, np.zeros((len(facet_points), 1))])
    values = element.tabulate(0, cell_points)[(0,) * dimension][on_facet]
    weights = values @ facet_rule.get_weights()
    return nodes[on_facet, :-1], weights


def kmv_facet_rule(dimension: int, degree: int) -> finat.quadrature.QuadratureRule:
    """Return the lumped facet quadrature rule of a KMV simplex.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex: 2 for the triangle, 3 for the tetrahedron.
    degree : int
        Degree of the KMV simplex.

    Returns
    -------
    finat.quadrature.QuadratureRule
        The rule of :func:`kmv_facet_points_and_weights`.
    """
    points, weights = kmv_facet_points_and_weights(dimension, degree)
    return finat.quadrature.QuadratureRule(
        finat.point_set.PointSet(points),
        weights,
        ref_el=FIAT.ufc_simplex(dimension - 1),
    )


def lumped_surface_quadrature_rule(V) -> dict:
    """Return the boundary quadrature rule that lumps the boundary mass matrix.

    A boundary term in the unknown of the next time step, such as the central
    time derivative of a non-reflecting boundary condition, keeps the operator of
    an explicit scheme diagonal only if its boundary mass matrix is diagonal.

    Parameters
    ----------
    V : firedrake.FunctionSpace
        Function space of the wave.

    Returns
    -------
    dict
        Measure keyword arguments of the rule: the rule of
        :func:`kmv_facet_rule` on KMV simplices, and otherwise the boundary rule
        of :func:`quadrature_rules`, which is the lumped Gauss-Lobatto-Legendre
        rule of the spectral elements.
    """
    qr_x, _, qr_s = quadrature_rules(V)
    if qr_x.get("scheme") == "KMV":
        dimension = topological_dimension(V.mesh())
        return {"scheme": kmv_facet_rule(dimension, qr_x["degree"])}
    return qr_s


# -------------------------- #
# Spectral method - Gauss-Lobatto-Legendre rule
# 1D
def gauss_lobatto_legendre_line_rule(degree):
    """Return GLL quad rule for a given degree in a line.

    Parameters
    ----------
    degree : int
        degree of the polynomial

    Returns
    -------
    result : obj
        quadrature rule
    """
    fiat_make_rule = FIAT.quadrature.GaussLobattoLegendreQuadratureLineRule
    fiat_rule = fiat_make_rule(FIAT.ufc_simplex(1), degree + 1)
    finat_ps = finat.point_set.GaussLobattoLegendrePointSet
    finat_qr = finat.quadrature.QuadratureRule
    return finat_qr(finat_ps(fiat_rule.get_points()), fiat_rule.get_weights())


# 3D
def gauss_lobatto_legendre_cube_rule(dimension, degree):
    """Return GLL quad rule for a given degree in a multidimensional space.

    Parameters
    ----------
    dimension : int
        dimension of the space
    degree : int
        degree of the polynomial

    Returns
    -------
    result : obj
        quadrature rule
    """
    make_tensor_rule = finat.quadrature.TensorProductQuadratureRule
    result = gauss_lobatto_legendre_line_rule(degree)
    for _ in range(1, dimension):
        line_rule = gauss_lobatto_legendre_line_rule(degree)
        result = make_tensor_rule([result, line_rule])
    return result
