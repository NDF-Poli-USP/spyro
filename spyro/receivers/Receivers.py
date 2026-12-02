"""Receivers class for evaluating efficiently point data."""

from functools import cached_property

from firedrake import *  # noqa: F403
from spyro.receivers.dirac_delta_projector import Delta_projector
from ..domains.space import create_function_space
from ..utils.typing import WaveType
import numpy as np
from scipy import sparse
from ..version_control import is_firedrake_new

if is_firedrake_new() is False:
    from firedrake.__future__ import interpolate
else:
    from firedrake import interpolate


class Receivers(Delta_projector):
    """Eveluate data at points based on Dirac Delta projection.

    Can interpolate receiver values at any point in the domain.
    These points do not need to coincide with points of the mesh or DOFs.

    ...

    Attributes
    ----------
    mesh : Firedrake.mesh
        mesh where receivers are located
    V : Firedrake.FunctionSpace object
        The space of the finite elements
    my_ensemble : Firedrake.ensemble_communicator
        An ensemble communicator
    dimension : int
        The dimension of the space
    degree : int
        Degree of the function space
    receiver_locations : list
        List of tuples containing all receiver locations
    num_receivers : int
        Number of receivers
    quadrilateral : boolean
        Boolean that specifies if cells are quadrilateral
    is_local : list of booleans
        List that checks if receivers are present in cores
        spatial paralelism

    Methods
    -------
    build_maps()
        Calculates and stores tabulations for interpolation
    interpolate(field)
        Interpolates field value at receiver locations
    apply_receivers_as_source(rhs_forcing, residual, IT)
        Applies receivers as source with values from residual
        in timestep IT, for usage with adjoint propagation
    """

    def __init__(self, wave):
        """Initialize class and gets all receiver parameters from input file.

        Parameters
        ----------
        wave : :class: 'Wave' object
            Waveform object that contains all simulation parameters

        Returns
        -------
        Receivers : :class: 'Receiver' object
        """
        super().__init__(wave)
        self.point_locations = wave.receiver_locations

        if self.dimension == 3 and wave.automatic_adjoint:
            # self.column_x = model["acquisition"]["num_rec_x_columns"]
            # self.column_y = model["acquisition"]["num_rec_y_columns"]
            # self.column_z = model["acquisition"]["num_rec_z_columns"]
            # self.number_of_points = self.column_x*self.column_y
            raise ValueError("Implement this later")
        else:
            self.number_of_points = wave.number_of_receivers

        self.is_local = [0] * self.number_of_points
        # Input-order index of each receiver this rank owns in the
        # vertex-only mesh; set by receiver_interpolator.
        self.vom_input_indices = None
        # Injection matrices of array misfits, by target space and shape.
        self._injection_matrices = {}
        # Vertex-only meshes of the receivers, by the arguments of
        # receiver_interpolator they were built with.
        self._vertex_only_meshes = {}
        if not self.automatic_adjoint:
            self.build_maps()

    def apply_receivers_as_source(self, rhs_forcing, residual, IT):
        """Inject receivers as a source.

        The adjoint operation of interpolation (injection).

        Injects residual, and timestep IT, at receiver locations
        as source and stores their value in the right hand side
        operator rhs_forcing.

        Parameters
        ----------
        rhs_forcing : object
            Firedrake assembled right hand side operator to store values
        residual : list
            List of residual values at different receiver locations
            and timesteps
        IT : int
            Desired time step number to get residual value from

        Returns
        -------
        rhs_forcing : object
            Firedrake assembled right hand side operator with injected values
        """
        for rid in range(self.number_of_points):
            value = residual[IT][rid]
            # A local receiver can sit in cell 0, so only None means non-local
            if self.is_local[rid] is not None:
                idx = np.int_(self.cellNodeMaps[rid])
                phis = self.cell_tabulations[rid]

                tmp = np.dot(phis, value)
                rhs_forcing.dat.data_with_halos[idx] += tmp
            else:
                tmp = rhs_forcing.dat.data_with_halos[0]

        return rhs_forcing

    def _receiver_function_space(self, receiver_mesh):
        """Return the VOM function space matching this receiver field."""
        if self.wave_type == WaveType.ISOTROPIC_ELASTIC:
            return create_function_space(
                receiver_mesh, "DG0", 0, dim=self.dimension,
            )
        elif self.wave_type == WaveType.ISOTROPIC_ACOUSTIC:
            return create_function_space(receiver_mesh, "DG0", 0)
        else:
            raise ValueError("Invalid wave type")

    @cached_property
    def _misfit_spaces(self):
        """Receiver spaces of an array misfit, built once.

        Returns
        -------
        tuple of firedrake.FunctionSpace
            The space in input order, where the array is written, and the
            space on the vertex-only mesh, where it is injected.
        """
        receiver_mesh = VertexOnlyMesh(self.mesh, self.point_locations)
        return (self._receiver_function_space(receiver_mesh.input_ordering),
                self._receiver_function_space(receiver_mesh))

    def apply_receivers_as_source_vertex_only_mesh(self, misfit_form, target_space):
        """Return receiver misfit injection as a VOM-built cofunction.

        This is the adjoint of the receiver interpolation used by the
        UFL-derived implemented adjoint.

        Parameters
        ----------
        misfit_form : firedrake.Function or array_like
            Receiver-space misfit at the current time step.  The implemented
            adjoint uses the ``Function`` produced while accumulating the
            functional during forward time integration.  Array input is kept for
            compatibility with callers that provide receiver values directly.
        target_space : firedrake.functionspaceimpl.WithGeometry
            Finite element space where the adjoint source cofunction is
            injected.

        Returns
        -------
        firedrake.Cofunction
            Cofunction on ``target_space.dual()`` containing the receiver
            misfit injected into the finite element adjoint source space.

        Raises
        ------
        TypeError
            If ``misfit_form`` is neither a Firedrake ``Function`` nor
            array-like receiver data.
        """
        try:
            V_r = misfit_form.function_space()
            value = misfit_form
        except AttributeError as exc:
            if not isinstance(misfit_form, (np.ndarray, list, tuple)):
                raise TypeError(
                    "misfit_form must be a Firedrake Function or array-like "
                    "receiver data."
                ) from exc
            # The injection is linear in the receiver values: its matrix is
            # built once and applied to the array of each time step.
            values = np.asarray(misfit_form, dtype=float)
            source = Cofunction(target_space.dual())
            matrix = self._injection_matrix(target_space, values.shape)
            source.dat.data_wo[:] = (matrix @ values.ravel()).reshape(
                source.dat.data_ro.shape
            )
            return source
        return Cofunction(target_space.dual()).interpolate(
            assemble(inner(value, TestFunction(V_r)) * dx(domain=V_r.mesh())),
        )

    def _injection_matrix(self, target_space, shape):
        """Matrix of the injection of an array misfit, built once per space.

        Parameters
        ----------
        target_space : firedrake.functionspaceimpl.WithGeometry
            Finite element space where the adjoint source is injected.
        shape : tuple of int
            Shape of the receiver values of one time step, in input order.

        Returns
        -------
        scipy.sparse.csr_matrix
            Maps the flattened receiver values to the flattened entries of
            the source cofunction that this rank owns.
        """
        key = (target_space, tuple(shape))
        if key not in self._injection_matrices:
            V_r_input, V_r = self._misfit_spaces
            columns = []
            for entry in range(int(np.prod(shape))):
                unit = np.zeros(shape)
                unit.flat[entry] = 1.0
                # The input ordering holds every receiver on rank 0 and none
                # on the other ranks, so each rank writes only what it owns.
                value_input = Function(V_r_input)
                local = value_input.dat.data_wo
                local[:] = unit[: local.shape[0]]
                value = interpolate(value_input, V_r)
                column = Cofunction(target_space.dual()).interpolate(
                    assemble(inner(value, TestFunction(V_r)) * dx(domain=V_r.mesh()))
                )
                columns.append(sparse.csr_matrix(column.dat.data_ro.reshape(-1, 1)))
            self._injection_matrices[key] = sparse.hstack(columns).tocsr()
        return self._injection_matrices[key]

    def receiver_interpolator(
        self,
        f,
        reorder=True,
        vom_tolerance=None,
        vom_missing_points_behaviour="error",
        vom_redundant=True,
        vom_name=None,
    ):
        """Return an interpolator object.

        Parameters
        ----------
        f : firedrake.Function
            A function to interpolate at receiver locations.
        reorder : bool, optional
            Flag indicating whether to reorder meshes for better cache
            locality. If not supplied, the default value in
            ``parameters["reorder_meshes"]`` is used.
        vom_missing_points_behaviour : {'warn', 'error', 'ignore'}, optional
            What to do when vertices that are outside of the mesh are
            discarded. If ``'warn'``, a warning is printed. If ``'error'``,
            a :class:`~.VertexOnlyMeshMissingPointsError` is raised. If
            ``'ignore'``, nothing is done. Default is ``'error'``.
        vom_tolerance : float, optional
            The relative tolerance (i.e. as defined on the reference cell) for
            the distance a point can be from a mesh cell and still be
            considered to be in the cell. Note that this tolerance uses an L1
            distance (aka 'manhattan', 'taxicab' or rectilinear distance), so
            it scales with the dimension of the mesh. The default is the
            parent mesh's ``tolerance`` property. Changing this from the
            default causes the parent mesh's spatial index to be rebuilt,
            which can take some time.
        vom_redundant : bool, optional
            If ``True``, the mesh is built using only the vertices specified on
            rank 0. If ``False``, the mesh is built using the vertices
            specified by each rank. Care must be taken when using
            ``redundant=False``; see the note below for more information.
        vom_name : str, optional
            The name of the vertex-only mesh. Default is ``None``.

        Returns
        -------
        firedrake.Interpolate
            An interpolation operator used to interpolate a firedrake
            function at the receiver locations.
        """
        # The receivers do not move, so their vertex-only mesh is built once
        # and reused by every forward: each new one leaves objects in
        # Firedrake's caches that are not all freed with it.
        key = (
            tuple(tuple(np.ravel(point).tolist()) for point in self.point_locations),
            reorder,
            vom_tolerance,
            vom_missing_points_behaviour,
            vom_redundant,
            vom_name,
        )
        if key not in self._vertex_only_meshes:
            vom = VertexOnlyMesh(
                self.mesh,
                self.point_locations,
                reorder=reorder,
                tolerance=vom_tolerance,
                missing_points_behaviour=vom_missing_points_behaviour,
                redundant=vom_redundant,
                name=vom_name,
            )
            self._vertex_only_meshes[key] = (
                vom,
                self._vom_input_indices(vom),
                self._receiver_function_space(vom),
            )
        _, self.vom_input_indices, V_r = self._vertex_only_meshes[key]
        return interpolate(f, V_r)

    def _vom_input_indices(self, vom: MeshGeometry) -> np.ndarray:
        """Input-order index of the receivers this rank owns in ``vom``.

        ``vom.input_ordering`` holds the points as supplied (all on rank 0,
        since the mesh is redundant); interpolating each point's position in
        that list onto ``vom`` gives, for every locally owned receiver, its
        column in the global shot record.

        Parameters
        ----------
        vom : firedrake.MeshGeometry
            Vertex-only mesh built from ``self.point_locations``.

        Returns
        -------
        numpy.ndarray
            One integer index per locally owned receiver.
        """
        position = Function(create_function_space(vom.input_ordering, "DG0", 0))
        position.dat.data_wo[:] = np.arange(position.dat.data_ro.shape[0])
        local_position = assemble(
            interpolate(position, create_function_space(vom, "DG0", 0))
        )
        return np.rint(local_position.dat.data_ro).astype(int)

    def gather_receiver_record(self, local_record: np.ndarray) -> np.ndarray:
        """Assemble the global shot record from the receivers each rank owns.

        Parameters
        ----------
        local_record : numpy.ndarray
            ``(nt, n_local[, dim])`` samples of this rank's receivers, in the
            order of the vertex-only mesh built by :meth:`receiver_interpolator`.

        Returns
        -------
        numpy.ndarray
            ``(nt, number_of_points[, dim])`` record in the order of the model
            dictionary, identical on every rank of the spatial communicator.
        """
        comm = self.mesh.comm
        global_record = np.full(
            (local_record.shape[0], self.number_of_points)
            + local_record.shape[2:],
            np.nan,
        )
        for indices, record in zip(
            comm.allgather(self.vom_input_indices),
            comm.allgather(local_record),
        ):
            global_record[:, indices] = record
        return global_record

    def new_at(self, udat, receiver_id):
        """Evaluate data at a point."""
        return super().new_at(udat, receiver_id)
