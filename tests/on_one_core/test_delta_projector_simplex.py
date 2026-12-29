"""Point evaluation of the Dirac delta receivers on triangles and tetrahedra."""

from types import SimpleNamespace

import firedrake as fire
import numpy as np
import pytest

from spyro.receivers.Receivers import Receivers
from spyro.utils.typing import WaveType
from spyro.version_control import get_compute_device

# Points inside the unit square and cube, away from the mesh vertices
POINTS_2D = [(0.13, 0.71), (0.52, 0.37), (0.88, 0.09)]
POINTS_3D = [(0.13, 0.71, 0.42), (0.52, 0.37, 0.66), (0.88, 0.09, 0.27)]


def smooth(coords: list, lib) -> object:
    """Return a smooth test field of the coordinates.

    Parameters
    ----------
    coords : list
        Coordinates, as UFL expressions or numpy arrays.
    lib : module
        ``firedrake`` for UFL coordinates, ``numpy`` for arrays.

    Returns
    -------
    ufl.core.expr.Expr or numpy.ndarray
        sin(3 x0) cos(2 x1) + x0 x1, plus x2 in 3D.
    """
    value = lib.sin(3 * coords[0]) * lib.cos(2 * coords[1]) + coords[0] * coords[1]
    if len(coords) == 3:
        value = value + coords[2]
    return value


def receivers_on(space: fire.FunctionSpace, points: list) -> Receivers:
    """Build Dirac delta receivers on a scalar function space.

    Parameters
    ----------
    space : firedrake.FunctionSpace
        Scalar space of the field read by the receivers.
    points : list
        Receiver locations.

    Returns
    -------
    Receivers
        Receivers evaluated through the cell tabulations.
    """
    wave = SimpleNamespace(
        automatic_adjoint=False,
        function_space=space,
        wave_type=WaveType.ISOTROPIC_ACOUSTIC,
        comm=None,
        dimension=space.mesh().geometric_dimension,
        degree=space.ufl_element().degree(),
        cell_type="triangle",
        use_vertex_only_mesh=False,
        compute_device=get_compute_device("cpu"),
        receiver_locations=points,
        number_of_receivers=len(points),
    )
    return Receivers(wave)


@pytest.mark.parametrize(
    "dimension, degree",
    [(2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (3, 4)],
)
def test_kmv_receivers_match_point_evaluation(dimension: int, degree: int) -> None:
    """The receivers read a KMV field as Firedrake's point evaluation does.

    The tabulation maps each point into the reference simplex through the
    vertex nodes of the element, whose order changes between FIAT versions.

    Parameters
    ----------
    dimension : int
        Spatial dimension.
    degree : int
        Polynomial degree.
    """
    if dimension == 2:
        mesh = fire.UnitSquareMesh(5, 4)
        points = POINTS_2D
    else:
        mesh = fire.UnitCubeMesh(3, 3, 2)
        points = POINTS_3D
    try:
        space = fire.FunctionSpace(mesh, "KMV", degree)
    except Exception:  # the released FIAT has no KMV tetrahedron of degree 4
        pytest.skip(f"No KMV element of degree {degree} in dimension {dimension}")
    field = fire.Function(space).interpolate(smooth(fire.SpatialCoordinate(mesh), fire))
    receivers = receivers_on(space, points)
    readings = np.array(receivers.interpolate(field.dat.data_ro))
    np.testing.assert_allclose(readings, field.at(points), rtol=0, atol=1e-12)
    # and, past the linear elements, both are close to the field itself
    if degree > 1:
        exact = smooth(np.array(points).T, np)
        np.testing.assert_allclose(readings, exact, rtol=0, atol=5e-2)
