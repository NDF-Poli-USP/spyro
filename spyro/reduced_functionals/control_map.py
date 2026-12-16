r"""Controls on a fixed parameter grid, mapped linearly onto the wave's fields.

The control :math:`m` of an inversion can live on a regular grid that never
changes (:class:`ParameterGrid`) while the wave is propagated on any mesh. On
a mesh each material field is a linear image of the grid values,
:math:`c_h = A_h m` (plus a part that does not depend on them, such as a
known water layer), and the derivative returns to the grid through the
transpose,

.. math::

    DJ(m) = A_h^T\, \frac{\partial J}{\partial c_h},

with :math:`\partial J / \partial c_h` the derivative, a cofunction, of the
functional of the mesh. The vector an optimizer sees then keeps its size
when the mesh changes, and the model is never interpolated from one mesh to
another. :class:`GridProjection` is such a map :math:`A_h` (any linear map
with its transpose, a :class:`ControlMap`, will do), and
:class:`GridReducedFunctional` composes it with any reduced functional of the
fields, such as
:class:`~spyro.reduced_functionals.FWIReducedFunctional` with either
adjoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

import firedrake as fire
import numpy as np
from mpi4py import MPI
from pyadjoint import Control, no_annotations
from pyadjoint.enlisting import Enlist
from pyadjoint.reduced_functional import AbstractReducedFunctional
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from femwavemesh import RectangularDomain, VelocityGrid

#: Firedrake family and degree of each parameter element.
_ELEMENTS = {"Q1": ("Q", 1), "DG0": ("DQ", 0)}


class ParameterGrid:
    """Fixed regular grid that holds the control of an inversion.

    The grid covers a rectangle with quadrilateral cells. Two elements have a
    diagonal mass matrix, which the lumped :math:`L^2` metric of
    :class:`~spyro.reduced_functionals.LumpedL2ReducedFunctional` needs:

    ``"Q1"``
        bilinear, with the values at the cell corners and the Gauss-Lobatto
        quadrature;
    ``"DG0"``
        one value per cell, at its centre.

    In both the model at a point is the bilinear interpolation of the
    neighbouring values (corners or centres), constant beyond the outermost
    ones.

    A known top layer, such as the water above a sea floor, can be fixed with
    ``fixed_layer``. Above its interface the model is the layer's value,
    whatever the grid holds; below, the interpolation uses only the values
    below the interface: a value above it is replaced, in the interpolation,
    by the first value below it in the same column. The interface is then a
    jump at its exact depth instead of a ramp one grid cell thick, and the
    model stays linear in the grid values, so the derivative is exact. The
    values above the interface do not change the model: their derivative is
    zero.

    Parameters
    ----------
    domain : femwavemesh.RectangularDomain
        Rectangle the grid covers, with ``z_min``, ``z_max``, ``x_min`` and
        ``x_max``.
    spacing : float
        Target cell size (km); adjusted so that the cells tile the domain.
    element : str, optional
        ``"Q1"`` (the default) or ``"DG0"``.
    comm : mpi4py.MPI.Comm, optional
        Communicator of the control. Default ``firedrake.COMM_WORLD``.
    fixed_layer : tuple of float, optional
        ``(depth, value)``: the model is ``value`` at the points strictly
        above the horizontal interface at ``depth`` (km, negative downwards).
        ``None`` (the default) has no fixed layer.

    Attributes
    ----------
    domain : femwavemesh.RectangularDomain
        The rectangle.
    element : str
        The element.
    comm : mpi4py.MPI.Comm
        Communicator of the control.
    space : firedrake.FunctionSpace
        Space of the control.
    shape : tuple of int
        Shape ``(n_z, n_x)`` of the values as an array, both coordinates
        increasing.
    origin : tuple of float
        Position ``(z, x)`` of the first value.
    dz, dx : float
        Spacing of the values.
    fixed_layer : tuple of float or None
        The fixed top layer.

    Raises
    ------
    ValueError
        If ``element`` is not one of the two elements.
    """

    def __init__(
        self,
        domain: RectangularDomain,
        spacing: float,
        element: str = "Q1",
        comm: MPI.Comm | None = None,
        fixed_layer: tuple[float, float] | None = None,
    ) -> None:
        if element not in _ELEMENTS:
            raise ValueError(f"element must be one of {sorted(_ELEMENTS)}.")
        self.domain = domain
        self.element = element
        self.comm = fire.COMM_WORLD if comm is None else comm
        self.fixed_layer = (
            None
            if fixed_layer is None
            else (float(fixed_layer[0]), float(fixed_layer[1]))
        )
        length_z = domain.z_max - domain.z_min
        length_x = domain.x_max - domain.x_min
        cells_z = max(1, round(length_z / spacing))
        cells_x = max(1, round(length_x / spacing))
        self.dz = length_z / cells_z
        self.dx = length_x / cells_x
        mesh = fire.RectangleMesh(
            cells_z, cells_x, length_z, length_x, quadrilateral=True, comm=self.comm
        )
        mesh.coordinates.dat.data[:, 0] += domain.z_min
        mesh.coordinates.dat.data[:, 1] += domain.x_min
        family, degree = _ELEMENTS[element]
        self.space = fire.FunctionSpace(mesh, family, degree)
        if element == "Q1":
            self.shape = (cells_z + 1, cells_x + 1)
            self.origin = (domain.z_min, domain.x_min)
        else:
            self.shape = (cells_z, cells_x)
            self.origin = (domain.z_min + 0.5 * self.dz, domain.x_min + 0.5 * self.dx)
        positions = (
            fire.Function(fire.VectorFunctionSpace(mesh, family, degree))
            .interpolate(mesh.coordinates)
            .dat.data_ro
        )
        row = np.rint((positions[:, 0] - self.origin[0]) / self.dz).astype(int)
        column = np.rint((positions[:, 1] - self.origin[1]) / self.dx).astype(int)
        # Position in the flattened array of each locally owned value.
        self._flat_index = row * self.shape[1] + column
        # Values used by the interpolation, as a matrix of the grid values.
        self._extension = self._layer_extension()

    def _layer_extension(self) -> csr_matrix:
        """Return the matrix that replaces the values above the fixed layer.

        Returns
        -------
        scipy.sparse.csr_matrix
            Square matrix of size :attr:`size`: the identity, except that a
            value above the interface takes the first value below it in its
            column.

        Raises
        ------
        ValueError
            If a column has no value below the interface.
        """
        n_z, _ = self.shape
        source = np.arange(self.size).reshape(self.shape)
        if self.fixed_layer is not None:
            depths = self.origin[0] + self.dz * np.arange(n_z)
            below = np.flatnonzero(depths <= self.fixed_layer[0])
            if below.size == 0:
                raise ValueError("The grid has no value below the fixed layer.")
            # Rows go upwards: every row above the interface takes the
            # highest row below it.
            top = below[-1]
            above = slice(top + 1, None)
            source[above, :] = source[top, :]
        return csr_matrix(
            (np.ones(self.size), (np.arange(self.size), source.ravel())),
            shape=(self.size, self.size),
        )

    def above_layer(self, z: np.ndarray) -> np.ndarray:
        """Return whether points are in the fixed layer.

        Parameters
        ----------
        z : numpy.ndarray
            Depths of the points.

        Returns
        -------
        numpy.ndarray
            Boolean, ``True`` strictly above the interface; all ``False``
            without a fixed layer.
        """
        z = np.asarray(z, dtype=float)
        if self.fixed_layer is None:
            return np.zeros(z.shape, dtype=bool)
        return z > self.fixed_layer[0]

    def fixed_values(self, z: np.ndarray) -> np.ndarray:
        """Return the part of the model that does not depend on the grid values.

        The model at points is ``sampling_matrix(z, x) @ values +
        fixed_values(z)``.

        Parameters
        ----------
        z : numpy.ndarray
            Depths of the points.

        Returns
        -------
        numpy.ndarray
            The layer's value in the fixed layer, zero elsewhere.
        """
        if self.fixed_layer is None:
            return np.zeros(np.shape(z))
        return np.where(self.above_layer(z), self.fixed_layer[1], 0.0)

    @property
    def size(self) -> int:
        """Int: Number of values of the grid, ``n_z * n_x``."""
        return self.shape[0] * self.shape[1]

    def to_array(self, field: fire.Function | fire.Cofunction) -> np.ndarray:
        """Return a field of the control space as an array.

        Parameters
        ----------
        field : firedrake.Function or firedrake.Cofunction
            Field in the control space or in its dual.

        Returns
        -------
        numpy.ndarray
            Values of shape :attr:`shape`, the same on every process.
        """
        flat = np.zeros(self.size)
        flat[self._flat_index] = field.dat.data_ro
        return self.comm.allreduce(flat).reshape(self.shape)

    def function(
        self, values: np.ndarray | float, name: str = "model"
    ) -> fire.Function:
        """Return a model of the control space from an array.

        Parameters
        ----------
        values : numpy.ndarray or float
            Values of shape :attr:`shape`, or one value for all of them.
        name : str, optional
            Name of the function.

        Returns
        -------
        firedrake.Function
            The model.
        """
        model = fire.Function(self.space, name=name)
        flat = np.broadcast_to(np.asarray(values, dtype=float), self.shape).ravel()
        model.dat.data_wo[:] = flat[self._flat_index]
        return model

    def cofunction(self, values: np.ndarray) -> fire.Cofunction:
        """Return a derivative in the dual of the control space from an array.

        Parameters
        ----------
        values : numpy.ndarray
            Derivative with respect to each value, of shape :attr:`shape`.

        Returns
        -------
        firedrake.Cofunction
            The derivative.
        """
        derivative = fire.Cofunction(self.space.dual())
        derivative.dat.data_wo[:] = np.asarray(values).ravel()[self._flat_index]
        return derivative

    @cached_property
    def lumped_mass(self) -> np.ndarray:
        """Numpy.ndarray: Lumped mass of each grid value, of shape :attr:`shape`."""
        return self.to_array(fire.assemble(fire.TestFunction(self.space) * fire.dx))

    def sampler(self, values: np.ndarray) -> VelocityGrid:
        """Return the model as a callable of the position.

        Parameters
        ----------
        values : numpy.ndarray
            Values of shape :attr:`shape`.

        Returns
        -------
        femwavemesh.VelocityGrid
            ``model(z, x)``, the bilinear interpolation of the values, with
            the fixed layer when the grid has one.
        """
        # Only the mesh adaptation samples the model as a callable, and it
        # depends on femwavemesh anyway.
        from femwavemesh import VelocityGrid

        extended = self._extension @ np.asarray(values, dtype=float).ravel()
        return VelocityGrid(
            extended.reshape(self.shape),
            self.origin[0],
            self.origin[1],
            self.dz,
            self.dx,
            fixed_layer=self.fixed_layer,
        )

    def sampling_matrix(self, z: np.ndarray, x: np.ndarray) -> csr_matrix:
        """Return the matrix that samples the model at points.

        Row ``i`` holds the bilinear weights of point ``i``; they are the
        weights of :meth:`sampler`, written as a matrix so that the transpose
        can be applied. With a fixed layer, the rows of the points in it are
        zero (add :meth:`fixed_values`) and the others interpolate only the
        values below the interface.

        Parameters
        ----------
        z : numpy.ndarray
            Depths of the points.
        x : numpy.ndarray
            Horizontal positions of the points.

        Returns
        -------
        scipy.sparse.csr_matrix
            Matrix of shape ``(n_points, size)``.
        """
        n_z, n_x = self.shape
        fz = np.clip(
            (np.asarray(z, dtype=float) - self.origin[0]) / self.dz, 0, n_z - 1.000001
        )
        fx = np.clip(
            (np.asarray(x, dtype=float) - self.origin[1]) / self.dx, 0, n_x - 1.000001
        )
        i = fz.astype(int)
        j = fx.astype(int)
        tz = fz - i
        tx = fx - j
        rows = np.tile(np.arange(len(i)), 4)
        columns = np.concatenate(
            [i * n_x + j, (i + 1) * n_x + j, i * n_x + j + 1, (i + 1) * n_x + j + 1]
        )
        weights = np.concatenate(
            [(1 - tz) * (1 - tx), tz * (1 - tx), (1 - tz) * tx, tz * tx]
        )
        weights *= np.tile(~self.above_layer(z), 4)
        bilinear = csr_matrix((weights, (rows, columns)), shape=(len(i), self.size))
        return (bilinear @ self._extension).tocsr()


class ControlMap(Protocol):
    """A linear map :math:`A_h` from the grid values onto a field of a mesh."""

    grid: ParameterGrid

    def apply(self, model: np.ndarray) -> np.ndarray:
        """Return the field's locally owned values for grid values.

        Parameters
        ----------
        model : numpy.ndarray
            Values on the grid.

        Returns
        -------
        numpy.ndarray
            Values of the field at the locally owned nodes.
        """

    def transpose(self, dual: np.ndarray) -> np.ndarray:
        """Return this process's part of :math:`A_h^T` applied to a derivative.

        Parameters
        ----------
        dual : numpy.ndarray
            Derivative with respect to the field at the locally owned nodes.

        Returns
        -------
        numpy.ndarray
            Flattened derivative with respect to the grid values; the sum
            over the processes of the grid's communicator is the derivative.
        """


class GridProjection:
    r"""Lumped :math:`L^2` projection of the parameter grid onto a field's space.

    The value at the node :math:`i` of the mesh is the average of the grid
    field weighted by its basis function,

    .. math::

        c_i = \frac{\int \varphi_i\, m\, dx}{\int \varphi_i\, dx},

    so a constant stays constant, and the transpose sends a derivative back
    to the grid as the integral of the gradient field against each grid basis
    function: every grid node receives the weight of its own area, whatever
    the nodes of the mesh. Sampling the grid at the nodes instead weights
    each grid node by the mesh nodes that happen to fall near it, which
    imprints the mesh on the model when the grid is finer than the node
    spacing.

    The integrals use a collapsed Gauss rule on each cell of the mesh, fine
    enough to resolve the grid cells (about two points per grid spacing along
    the longest cell). The fixed layer of the grid enters through the grid
    field, so an element above the interface keeps the fixed value.

    Parameters
    ----------
    grid : ParameterGrid
        Parameter grid of the control.
    space : firedrake.FunctionSpace
        Scalar space of the field on the mesh.

    Attributes
    ----------
    grid : ParameterGrid
        Parameter grid of the control.
    degree : int
        Degree of the quadrature rule.
    """

    def __init__(self, grid: ParameterGrid, space: fire.FunctionSpace) -> None:
        self.grid = grid
        mesh = space.mesh()
        diameters = (
            fire.Function(fire.FunctionSpace(mesh, "DG", 0))
            .interpolate(fire.CellDiameter(mesh))
            .dat.data_ro
        )
        longest = mesh.comm.allreduce(float(diameters.max(initial=0.0)), op=MPI.MAX)
        points = int(np.clip(np.ceil(2.0 * longest / min(grid.dz, grid.dx)), 3, 24))
        self.degree = 2 * points - 1
        element = fire.FiniteElement(
            "Quadrature", mesh.ufl_cell(), self.degree, quad_scheme="canonical"
        )
        quadrature = fire.FunctionSpace(mesh, element)
        coordinates = (
            fire.Function(fire.VectorFunctionSpace(mesh, element))
            .interpolate(fire.SpatialCoordinate(mesh))
            .dat.data_ro_with_halos
        )
        self._measure = fire.dx(degree=self.degree, scheme="canonical")
        self._space = space
        self._field = fire.Function(quadrature)
        self._sampling = grid.sampling_matrix(coordinates[:, 0], coordinates[:, 1])
        self._fixed = grid.fixed_values(coordinates[:, 0])
        self._owned = len(self._field.dat.data_ro)
        self._weights = fire.assemble(
            fire.TestFunction(quadrature) * self._measure
        ).dat.data_ro.copy()
        self._integrals = fire.assemble(
            fire.TestFunction(space) * self._measure
        ).dat.data_ro.copy()

    def apply(self, model: np.ndarray) -> np.ndarray:
        """Project grid values onto the field's space.

        Parameters
        ----------
        model : numpy.ndarray
            Values on the grid.

        Returns
        -------
        numpy.ndarray
            Values of the field at the locally owned nodes.
        """
        self._field.dat.data_with_halos[:] = (
            self._sampling @ np.ravel(model) + self._fixed
        )
        moments = fire.assemble(
            fire.TestFunction(self._space) * self._field * self._measure
        )
        return moments.dat.data_ro / self._integrals

    def transpose(self, dual: np.ndarray) -> np.ndarray:
        """Apply the transpose of :meth:`apply` to a derivative.

        Parameters
        ----------
        dual : numpy.ndarray
            Derivative with respect to the field at the locally owned nodes
            (a cofunction of its space).

        Returns
        -------
        numpy.ndarray
            This process's part of the derivative with respect to the grid
            values, flattened; the sum over the processes is the derivative.
        """
        scaled = fire.Function(self._space)
        scaled.dat.data[:] = dual / self._integrals
        values = fire.Function(self._field.function_space()).interpolate(scaled)
        owned = self._sampling[: self._owned]
        return owned.T @ (self._weights * values.dat.data_ro)


class GridReducedFunctional(AbstractReducedFunctional):
    r"""A reduced functional of fields, as a functional of grid values.

    For a functional :math:`\widehat J(c_1, \dots, c_k)` of fields on a mesh
    and a linear map :math:`c_i = A_i m_i` (plus a fixed part) from the grid
    values of each control, this is :math:`m \mapsto \widehat J(A m)`, with
    the derivative :math:`A_i^T\, \partial \widehat J / \partial c_i` of each
    control. The functional of the fields does the forward and its adjoint,
    whichever adjoint that is; this composition only moves values and
    derivatives between the grid and the mesh.

    Parameters
    ----------
    functional : pyadjoint.reduced_functional.AbstractReducedFunctional
        Functional of the fields, with one control per map, in order.
    maps : sequence of ControlMap
        Map of each control. Every map's grid must live on the communicator
        of the fields' mesh.
    initial : sequence of numpy.ndarray
        Starting grid values of each control.
    gradient_masks : sequence of numpy.ndarray or None, optional
        Weights of shape ``grid.shape`` that multiply the derivative of each
        control, zero where the model is known (the water); ``None`` for a
        control without a mask. A masked derivative is the derivative of
        :math:`J` only where the mask is one or where :math:`J` does not
        depend on the value (above a fixed layer of the grid).

    Attributes
    ----------
    functional : pyadjoint.reduced_functional.AbstractReducedFunctional
        The functional of the fields.
    maps : list of ControlMap
        The map of each control.
    value : float or None
        The functional at the last values evaluated.

    Raises
    ------
    ValueError
        If the numbers of maps, controls and starting values differ.
    """

    def __init__(
        self,
        functional: AbstractReducedFunctional,
        maps: Sequence[ControlMap],
        initial: Sequence[np.ndarray],
        gradient_masks: Sequence[np.ndarray | None] | None = None,
    ) -> None:
        self.functional = functional
        self.maps = list(maps)
        fields = [control.control for control in Enlist(functional.controls)]
        if not len(self.maps) == len(fields) == len(initial):
            raise ValueError(
                f"{len(self.maps)} maps, {len(initial)} starting values and "
                f"{len(fields)} controls: one of each per control is needed."
            )
        masks = [None] * len(self.maps) if gradient_masks is None else gradient_masks
        self._masks = [
            (
                None
                if mask is None
                else np.asarray(mask, dtype=float).reshape(m.grid.shape)
            )
            for mask, m in zip(masks, self.maps)
        ]
        self._spaces = [field.function_space() for field in fields]
        controls = [
            Control(m.grid.function(values)) for m, values in zip(self.maps, initial)
        ]
        # Delisted like pyadjoint's own: a bare control for a single one.
        self._controls = Enlist(controls[0] if len(controls) == 1 else controls)
        self.value = None

    @property
    def controls(self) -> Enlist:
        """:class:`pyadjoint.enlisting.Enlist`: The grid values, one per control."""
        return self._controls

    @no_annotations
    def fields(self, values: object) -> list[fire.Function]:
        """Return the fields of the mesh for grid values.

        Parameters
        ----------
        values : firedrake.Function or sequence of firedrake.Function
            Grid values of each control.

        Returns
        -------
        list of firedrake.Function
            :math:`A_i m_i` of each control.
        """
        fields = []
        for m, space, value in zip(self.maps, self._spaces, Enlist(values)):
            field = fire.Function(space)
            field.dat.data_wo[:] = m.apply(m.grid.to_array(value))
            fields.append(field)
        return fields

    def __call__(self, values: object) -> float:
        """Return the functional at new grid values.

        Parameters
        ----------
        values : firedrake.Function or sequence of firedrake.Function
            Grid values of each control.

        Returns
        -------
        float
            The functional.
        """
        for control, value in zip(self._controls, Enlist(values)):
            control.update(value)
        fields = self.fields(values)
        self.value = float(self.functional(fields[0] if len(fields) == 1 else fields))
        return self.value

    @no_annotations
    def derivative(self, adj_input: float = 1.0, apply_riesz: bool = False) -> object:
        """Return the derivative where the functional was last evaluated.

        Parameters
        ----------
        adj_input : float, optional
            Adjoint value of the functional, which scales the derivative.
        apply_riesz : bool, optional
            Return the gradient in the lumped :math:`L^2` metric of each
            grid instead of the derivative.

        Returns
        -------
        firedrake.Cofunction or firedrake.Function or list
            One per control.
        """
        derivatives = Enlist(self.functional.derivative(adj_input=adj_input))
        result = []
        for m, mask, derivative in zip(self.maps, self._masks, derivatives):
            local = m.transpose(derivative.dat.data_ro)
            total = m.grid.comm.allreduce(local).reshape(m.grid.shape)
            if mask is not None:
                total = total * mask
            if apply_riesz:
                result.append(m.grid.function(total / m.grid.lumped_mass))
            else:
                result.append(m.grid.cofunction(total))
        return self._controls.delist(result)

    def tlm(self, m_dot: object) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("GridReducedFunctional has no tangent linear model.")

    def hessian(
        self,
        m_dot: object,
        hessian_input: object = None,
        evaluate_tlm: bool = True,
        apply_riesz: bool = False,
    ) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.
        hessian_input : pyadjoint.OverloadedType, optional
            Hessian value of the functional result.
        evaluate_tlm : bool, optional
            Whether to evaluate the tangent linear model first.
        apply_riesz : bool, optional
            Whether to return the primal result instead of the dual one.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("GridReducedFunctional has no Hessian action.")
