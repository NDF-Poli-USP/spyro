"""Receivers class for evaluating efficiently point data."""

from firedrake import *  # noqa: F403
from spyro.receivers.dirac_delta_projector import Delta_projector
from ..domains.space import create_function_space
from ..utils.typing import WaveType
import numpy as np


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
        # Vertex-only meshes of the receivers, by the arguments of
        # receiver_interpolator they were built with, and the key of the one
        # the last forward sampled with.
        self._vertex_only_meshes = {}
        self._current_vertex_only_mesh = None
        # Receiver function and injection form of array misfits, by
        # vertex-only mesh, reused at every time step.
        self._array_misfit_forms = {}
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

    def apply_receivers_as_source_vertex_only_mesh(self, misfit_form, target_space):
        """Return receiver misfit injection as a VOM-built cofunction.

        This is the adjoint of the receiver interpolation used by the
        UFL-derived implemented adjoint.

        Parameters
        ----------
        misfit_form : firedrake.Function or array_like
            Receiver-space misfit at the current time step. With the
            functional evaluated at every time step, the implemented adjoint
            passes the ``Function`` produced during the forward; with the
            functional evaluated after the solve, it passes a row of the
            misfit record: the values at every receiver, in input order,
            with a trailing component axis for a vector (elastic) wave.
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
        ValueError
            If an array misfit does not hold one row per receiver.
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
            # Each rank writes the receivers it owns on the vertex-only mesh
            # of the forward and injects them as a receiver function, with a
            # form built once.
            value, form = self._array_misfit_form()
            value.dat.data_wo[:] = self._values_on_vertex_only_mesh(misfit_form)
            return Cofunction(target_space.dual()).interpolate(assemble(form))
        return Cofunction(target_space.dual()).interpolate(
            assemble(inner(value, TestFunction(V_r)) * dx(domain=V_r.mesh())),
        )

    def _array_misfit_form(self):
        """Receiver function and injection form of array misfits.

        Both live on the vertex-only mesh the last forward sampled with (the
        default one if none has), and are built once per vertex-only mesh.

        Returns
        -------
        value : firedrake.Function
            Receiver function that the misfit values of a time step are
            written to.
        form : ufl.Form
            One-form on the receiver space whose assembly is the misfit
            cofunction of ``value``.
        """
        if self._current_vertex_only_mesh is None:
            self._vertex_only_mesh()
        key = self._current_vertex_only_mesh
        if key not in self._array_misfit_forms:
            _, _, V_r = self._vertex_only_meshes[key]
            value = Function(V_r)
            form = inner(value, TestFunction(V_r)) * dx(domain=V_r.mesh())
            self._array_misfit_forms[key] = (value, form)
        return self._array_misfit_forms[key]

    def _values_on_vertex_only_mesh(self, values):
        """Restrict receiver values in input order to the receivers this rank owns.

        Parameters
        ----------
        values : array_like
            Values of one time step at every receiver, in input order, with a
            trailing component axis for a vector (elastic) wave.

        Returns
        -------
        numpy.ndarray
            Values of the receivers this rank owns, in the order of the
            vertex-only mesh.

        Raises
        ------
        ValueError
            If ``values`` does not hold one row per receiver.
        """
        values = np.asarray(values, dtype=float)
        if values.shape[0] != self.number_of_points:
            raise ValueError(
                f"The misfit has {values.shape[0]} receivers; "
                f"expected {self.number_of_points}."
            )
        return values[self.vom_input_indices]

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
        V_r = self._vertex_only_mesh(
            reorder=reorder,
            vom_tolerance=vom_tolerance,
            vom_missing_points_behaviour=vom_missing_points_behaviour,
            vom_redundant=vom_redundant,
            vom_name=vom_name,
        )
        return interpolate(f, V_r)

    def _vertex_only_mesh(
        self,
        reorder=True,
        vom_tolerance=None,
        vom_missing_points_behaviour="error",
        vom_redundant=True,
        vom_name=None,
    ):
        """Build or reuse the vertex-only mesh of the receivers.

        The receivers do not move, so their vertex-only mesh is built once
        and reused by every forward and by the injection of array misfits:
        each new one leaves objects in Firedrake's caches that are not all
        freed with it. Sets :attr:`vom_input_indices` for the mesh returned.

        Parameters
        ----------
        reorder, vom_tolerance, vom_missing_points_behaviour, vom_redundant, vom_name
            As in :meth:`receiver_interpolator`.

        Returns
        -------
        firedrake.functionspaceimpl.WithGeometry
            Receiver space on the vertex-only mesh.
        """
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
        self._current_vertex_only_mesh = key
        return V_r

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
        nt = local_record.shape[0]
        trailing = local_record.shape[2:]
        # The samples travel in a single buffer collective, receiver by
        # receiver: pickling the records would hold several full copies of the
        # global record on every rank at once.
        send = np.ascontiguousarray(np.moveaxis(local_record, 1, 0), dtype=float)
        indices = comm.allgather(self.vom_input_indices)
        per_receiver = nt * int(np.prod(trailing, dtype=int))
        counts = [len(rank_indices) * per_receiver for rank_indices in indices]
        received = np.empty(sum(counts))
        comm.Allgatherv(send.ravel(), [received, counts])
        global_record = np.full(
            (nt, self.number_of_points) + trailing,
            np.nan,
        )
        start = 0
        for rank_indices, count in zip(indices, counts):
            end = start + count
            block = received[start:end].reshape((len(rank_indices), nt) + trailing)
            global_record[:, rank_indices] = np.moveaxis(block, 0, 1)
            start = end
        return global_record

    def new_at(self, udat, receiver_id):
        """Evaluate data at a point."""
        return super().new_at(udat, receiver_id)
