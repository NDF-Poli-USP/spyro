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
        matrix. On KMV tetrahedra of degrees 2 to 4 this is the rule of
        :func:`kmv_tetrahedron_stiffness_rule`; on other KMV cells it is
        ``qr_x``.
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
        if cell_geometry == tetrahedron and degree in KMV_TETRAHEDRON_STIFFNESS_ORBITS:
            qr_k = {"scheme": kmv_tetrahedron_stiffness_rule(degree)}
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


# Stiffness quadrature rules for the KMV tetrahedra of degrees 2, 3 and 4 (15, 32 and
# 65 nodes): Tables 3, 4 and 6 of Geevers, Mulder and van der Vegt (2019). Each entry is
# an orbit of points under the symmetries of the tetrahedron: its type, its weight and
# the parameters of its barycentric generator.
KMV_TETRAHEDRON_STIFFNESS_ORBITS = {
    2: (
        ("[3,1]", 0.01224884051939366, (0.09273525031089123,)),
        ("[3,1]", 0.01878132095300264, (0.3108859192633006,)),
        ("[2,2]", 0.007091003462846911, (0.04550370412564965,)),
    ),
    3: (
        ("[3,1]", 0.008382813462606309, (0.08360982293995379,)),
        ("[3,1]", 0.01062803097330636, (0.3195556046935656,)),
        ("[2,1,1]", 0.005973459577178217, (0.06366100187501753, 0.3362519222398494)),
        ("[4]", 0.01894177399687740, ()),
    ),
    4: (
        ("[3,1]", 0.001137453809249273, (0.04091036488546224,)),
        ("[3,1]", 0.006907244220995018, (0.1942594527940223,)),
        ("[3,1]", 0.004458749819772567, (0.3166409312612929,)),
        ("[2,2]", 0.001389883779363477, (0.02776256108257648,)),
        ("[2,2]", 0.004236295194116969, (0.1022199785693040,)),
        ("[2,1,1]", 0.001788418107829456, (0.03511432271187172, 0.2097218125202450)),
        ("[2,1,1]", 0.003642034272731381, (0.1790174868402900, 0.03980830656880513)),
        ("[2,1,1]", 0.001477531071582210, (0.4192720711456938, 0.008950317872961031)),
    ),
}


def tetrahedron_orbit(orbit_type: str, parameters: tuple[float, ...]) -> list[tuple]:
    """Return the points of an orbit under the symmetries of the reference tetrahedron.

    Parameters
    ----------
    orbit_type : str
        Orbit type of Geevers, Mulder and van der Vegt (2019), Table 2: ``"[4]"``
        (centre), ``"[3,1]"``, ``"[2,2]"`` or ``"[2,1,1]"``.
    parameters : tuple of float
        Parameters of the barycentric generator: none for ``"[4]"``, ``(c,)`` for
        ``(c, c, c, 1 - 3c)``, ``(d,)`` for ``(d, d, 1/2 - d, 1/2 - d)`` and
        ``(f1, f2)`` for ``(f1, f1, f2, 1 - 2 f1 - f2)``.

    Returns
    -------
    list of tuple
        Distinct points of the orbit in the coordinates of the reference
        tetrahedron with vertices at the origin and the unit vectors, sorted.

    Raises
    ------
    ValueError
        If ``orbit_type`` is not one of the supported types.
    """
    generators = {
        "[4]": lambda: (0.25, 0.25, 0.25, 0.25),
        "[3,1]": lambda c: (c, c, c, 1 - 3 * c),
        "[2,2]": lambda d: (d, d, 0.5 - d, 0.5 - d),
        "[2,1,1]": lambda f1, f2: (f1, f1, f2, 1 - 2 * f1 - f2),
    }
    if orbit_type not in generators:
        raise ValueError(f"Unknown orbit type {orbit_type!r}")
    barycentric = generators[orbit_type](*parameters)
    # The last three barycentric coordinates are the reference coordinates
    return sorted({b[1:] for b in itertools.permutations(barycentric)})


def kmv_tetrahedron_stiffness_points_and_weights(
    degree: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points and weights of the stiffness rule of a KMV tetrahedron.

    The rules of Geevers, Mulder and van der Vegt [1]_ are exact for the products of
    the polynomials of degree ``degree - 1`` with the derivatives of the KMV space,
    have positive weights and are free of spurious modes. These conditions give the
    optimal convergence rate, with fewer points than the KMV rule of the mass matrix.

    Parameters
    ----------
    degree : int
        Degree of the KMV tetrahedron: 2, 3 or 4.

    Returns
    -------
    points : numpy.ndarray
        The 14, 21 or 60 points on the reference tetrahedron, of shape ``(n, 3)``.
    weights : numpy.ndarray
        The weights of the points, of shape ``(n,)``.

    Raises
    ------
    ValueError
        If no stiffness rule is available for ``degree``.

    References
    ----------
    .. [1] S. Geevers, W. A. Mulder and J. J. W. van der Vegt, "Efficient quadrature
       rules for computing the stiffness matrices of mass-lumped tetrahedral
       elements for linear wave problems", SIAM J. Sci. Comput., 2019,
       doi:10.1137/18M1198557.
    """
    if degree not in KMV_TETRAHEDRON_STIFFNESS_ORBITS:
        raise ValueError(f"No KMV tetrahedron stiffness rule of degree {degree}")
    points = []
    weights = []
    for orbit_type, weight, parameters in KMV_TETRAHEDRON_STIFFNESS_ORBITS[degree]:
        orbit = tetrahedron_orbit(orbit_type, parameters)
        points.extend(orbit)
        weights.extend([weight] * len(orbit))
    return np.asarray(points), np.asarray(weights)


def kmv_tetrahedron_stiffness_rule(degree: int) -> finat.quadrature.QuadratureRule:
    """Return the stiffness quadrature rule of a KMV tetrahedron.

    Parameters
    ----------
    degree : int
        Degree of the KMV tetrahedron: 2, 3 or 4.

    Returns
    -------
    finat.quadrature.QuadratureRule
        The rule of :func:`kmv_tetrahedron_stiffness_points_and_weights`.

    Raises
    ------
    ValueError
        If no stiffness rule is available for ``degree``.
    """
    points, weights = kmv_tetrahedron_stiffness_points_and_weights(degree)
    return finat.quadrature.QuadratureRule(finat.point_set.PointSet(points), weights)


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
