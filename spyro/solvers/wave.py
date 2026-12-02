from abc import abstractmethod, ABCMeta
from collections.abc import Callable
import warnings
import firedrake as fire
from spyro.mpi.spyro_mpi import SpyroEnsemble

from .time_integration_central_difference import \
    _propagate_forward_central_difference as _forward_time_integrator
from ..domains.quadrature import quadrature_rules
from ..domains.space import check_function_space_type, create_function_space
from ..io import Model_parameters
from ..io import material_properties_io
from ..io.parallelism_wrappers import ensemble_propagator
from ..io.simulation_logger import SimulationLogger
from ..receivers.Receivers import Receivers
from ..sources.Sources import Sources
from .solver_parameters import get_default_parameters_for_method
from ..utils import eval_functions_to_ufl
from ..utils.physical_parameters import PhysicalParameters
from ..utils.error_management import validate_enum
from ..utils.typing import (AdjointType, FunctionalEvaluationMode, AbsorbingBCsType,
                            ImplementedAdjointDerivation, LayerShapeType, WaveType)
from .modal.modal_sol import Modal_Solver
from .automatic_differentiation_solver import AutomatedAdjoint


fire.set_log_level(fire.ERROR)


class Wave(Model_parameters, metaclass=ABCMeta):
    """
    Base class for wave equation solvers.

    Attributes:
    -----------
    comm : `object`
        An object representing the communication interface.
    boundary_idx_map: dict
        Mapping of boundary IDs for applying absorbing boundary conditions.
    initial_velocity_model: `Firedrake.Function`
        Initial velocity model.
    function_space: firedrake function space
        Function space for the wave equation.
    current_time: float
        Current time of the simulation.
    solver_parameters: Python object
        Contains solver parameters.
    real_shot_record: `Firedrake.Function`
        Real shot record.
    mesh: `Firedrake.Mesh`
        Mesh used in the simulation (2D or 3D).
    mesh_parameters : `Python object`
        Contains mesh parameters.
    mesh_x: `ufl.geometry.SpatialCoordinate`
        Symbolic coordinate x of the mesh object.
    mesh_y: `ufl.geometry.SpatialCoordinate`
        Symbolic coordinate y of the mesh object.
    mesh_z : `ufl.geometry.SpatialCoordinate`
        Symbolic coordinate z of the mesh object.
    sources: Sources object
        Contains information about sources.
    receivers: Receivers object
        Contains information about receivers.
    path_case_abc : `string`
        Path to save data for the abc case study.
    path_save : `string`
        Path to save data
    mesh_ops : `meshing_operations.MeshOps` or `meshing_HABC.HABCMesh`.
        Mesh operation manager
    layer_ops : `habc.HABCLayer` or `pml_nsnc.PMLLayer`
        ABC layer operation manager.

    Methods:
    --------
    get_and_set_maximum_dt()
        Calculates and/or sets maximum dt.
    get_mass_matrix_diagonal()
        Returns diagonal of mass matrix.
    get_spatial_coordinates()
        Get the coordinates of the mesh.
    set_mesh()
        Sets or calculates new mesh.
    set_initial_velocity_model()
        Sets initial velocity model.
    set_last_solve_as_real_shot_record()
        Sets last solve as real shot record.
    set_solver_parameters()
        Sets new or default solver parameters.

    Notes
    -----
    New attributes added to the wave object in mesh_parameters:
    mesh_parameters.alpha : `float`
        Ratio between the representative mesh dimensions.
    mesh_parameters.diam_mesh : `ufl.geometry.CellDiameter`
        Mesh cell diameters.
    mesh_parameters.lmin : `float`
        Minimum mesh size.
    mesh_parameters.lmax : `float`
        Maxmum mesh size.
    mesh_parameters.tol : `float`
        Tolerance for searching nodes in the mesh.
    """

    #: The physical parameters the equation is written in terms of. Solvers
    #: override this with the material parameters of their own equation.
    _physical_parameter_names = frozenset()

    def __init__(self, dictionary=None, wave_type=WaveType.NONE, comm=None):
        """Wave object solver. Contains both the forward solver
        and gradient calculator methods.

        Parameters
        ----------
        dictionary : `dict`, optional
            A dictionary containing the input parameters for the Wave class.
            Default is None
        wave_type : `typing.WaveType`, optional
            The type of wave equation to solve. Default is `WaveType.NONE`
        comm : `object`, optional
            MPI communicator for parallel execution. Default is `None`.

        Returns
        -------
        None

        model_parameters : `Python object`
            Contains model parameters.
        """

        super().__init__(dictionary=dictionary, comm=comm)
        self.initial_velocity_model = None
        self.gradient_mask_available = False

        # Setting wave type
        self.wave_type = validate_enum("wave_type", wave_type, WaveType)

        self.function_space = None
        self.dg0_scalar_function_space = None
        self.dg0_vector_function_space = None
        self.scalar_function_space = None
        self.vector_function_space = None
        self.tensor_function_space0 = None
        self.tensor_function_space1 = None
        self._forward_solution_receivers = None
        self._store_forward_time_steps = False
        # Checkpointing of the UFL-derived adjoint, set by
        # ``enable_checkpointing``: the schedule (or a factory of schedules)
        # of the next forward, the manager the last forward left behind, the
        # parent of its disk checkpoints and an observer of the first forward.
        self.checkpoint_schedule = None
        self.checkpoint_manager = None
        self.checkpoint_scratch = None
        self.checkpoint_observer = None
        self.forward_solution = None
        self.adjoint_solution = None
        self.adjoint_type = AdjointType.NONE
        # Controls of the UFL-derived implemented adjoint; ``None`` selects
        # every independent physical parameter.
        self.implemented_adjoint_control_parameters = None
        # Dirichlet conditions of the forward step, also applied (homogeneous)
        # by the UFL-derived adjoint.
        self.bcs = []
        self.automated_adjoint = None
        self.functional_value = None
        self.misfit = None
        # Optional time-receiver weights of the misfit, shaped like the shot
        # record of one propagation; ``None`` weighs every sample by one.
        self.misfit_window = None
        self.forward_residual_form = None
        self.forward_residual_states = None
        self.current_time = 0.0
        # Expression to define sources through UFL (less efficient)
        self.source_expression = None
        self.adjoint_source_function = None
        self.set_solver_parameters()

        # Create or get the mesh
        self.mesh = self.get_mesh()
        self.c = None
        self.sources = None
        self.real_shot_record = None

        self.set_solver_parameters()

        # Mesh manager
        self.mesh_manager()

        # Getting parameters from the mesh
        if self.mesh is not None:
            self.building_mesh_derived_parameters()
        elif self.mesh_parameters.mesh_type == "firedrake_mesh":
            warnings.warn(
                "No mesh file, Firedrake mesh will be automatically generated."
            )
        else:
            warnings.warn("No mesh found. Please define a mesh.")

        # Creating absorbing layer manager if needed
        if self.abc_active:
            self.layer_manager()

        # Logger
        self.simulation_logger = SimulationLogger(self.read_outputs)
        self.simulation_logger.add_field(
            "forward", self.get_function_name(), lambda: self.get_function()
        )

        self._physical_parameters = PhysicalParameters()

    def enable_checkpointing(
        self,
        schedule: object,
        scratch: str | None = None,
        observer: Callable[[int, fire.Function], None] | None = None,
    ) -> None:
        """Checkpoint the forward for the UFL-derived adjoint's reverse sweep.

        Instead of storing every forward state, the forward keeps the restart
        pairs ``schedule`` asks for, and the reverse sweep of
        :func:`~spyro.solvers.backward_time_integration.backward_wave_propagator`
        recomputes the states in between. No tape is recorded: the
        :class:`~spyro.solvers.checkpointing.CheckpointManager` the forward
        leaves on :attr:`checkpoint_manager` replays the forward itself.

        Parameters
        ----------
        schedule : checkpoint_schedules.CheckpointSchedule or callable or None
            Schedule of the next forward, or a function of the number of time
            steps returning one, which gives every propagation a fresh
            schedule. A schedule is consumed by the forward it drives, so an
            instance serves a single propagation. ``None`` stores every
            forward state, as without checkpointing.
        scratch : str, optional
            Parent directory of the rank-local directory disk checkpoints are
            written to. Defaults to the system's temporary directory.
        observer : callable, optional
            Called as ``observer(step, state)`` once per step of the first
            forward. Replay never repeats this observation.

        Returns
        -------
        None
            The solver is configured in place. Any manager a previous forward
            left is closed.

        See Also
        --------
        spyro.solvers.checkpointing.checkpoint_schedule :
            The schedule spyro builds from a number of snapshots.
        """
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.close()
        self.checkpoint_schedule = schedule
        self.checkpoint_manager = None
        self.checkpoint_scratch = scratch
        self.checkpoint_observer = observer

    def forward_solve(self):
        """Solve the forward problem.

        Under the automated adjoint this is the unit of recording: one
        forward solve is one tape. Any previous recording is dropped here,
        so a solve is never annotated on top of an earlier one, while the
        shots propagated within this solve accumulate on the tape it starts
        -- the functional sums over them, so the gradient has to be the
        gradient of that sum.

        Returns
        -------
        None
        """
        SpyroEnsemble.print("\nSolving Forward Problem")
        self.prepare_forward_solve()
        self.wave_propagator()

    def prepare_forward_solve(self) -> None:
        """Build what a forward solve propagates the shots with.

        The function space, the material parameters and the solver operators,
        from the current model; under the automated adjoint, the previous
        recording is also dropped. :meth:`forward_solve` calls this once and
        then propagates every shot of this ensemble member. A caller that
        propagates the shots one at a time calls it once too, and then
        ``wave_propagator(source_nums=...)`` for each propagation.

        Returns
        -------
        None
            The solver is rebuilt in place.
        """
        if self.function_space is None:
            self.force_rebuild_function_space()

        if self.abc_type in [AbsorbingBCsType.NOABCS, AbsorbingBCsType.NRBC]:
            self._initialize_model_parameters()
        if self.adjoint_type == AdjointType.AUTOMATED_ADJOINT:
            self.automated_adjoint.clear_tape()
        self.matrix_building()

    def force_rebuild_function_space(self):
        if self.mesh is None:
            self.mesh = self.get_mesh()
        self.building_mesh_derived_parameters(include_model_parameters=True)

    @abstractmethod
    def matrix_building(self):
        """Builds the matrix for the forward problem."""
        pass

    def get_absorbing_boundaries(self):
        """Get the absorbing boundaries for the problem.

        Parameters:
        -----------
        None

        Returns:
        --------
        boundaries : `tuple`
            Tuple containing the boundary boolean labels for applying absorbing BCs.
            - (absorb_top, absorb_bottom, absorb_right, absorb_left) for 2D
            - (absorb_top, absorb_bottom, absorb_right,
                absorb_left, absorb_front, absorb_back) for 3D
        """
        boundaries = (self.absorb_top, self.absorb_bottom,
                      self.absorb_right, self.absorb_left)

        if self.dimension == 3:
            boundaries += (self.absorb_front, self.absorb_back,)

        return boundaries

    def building_mesh_derived_parameters(self, include_model_parameters=False):
        """Build parameters that are derived from the mesh."""
        coordinates = self.mesh_ops._set_spatial_coordinates(self.mesh)
        self.mesh_z, self.mesh_x = coordinates[0], coordinates[1]
        if self.dimension == 3:
            self.mesh_y = coordinates[2]
        self._build_function_space()
        self._map_sources_and_receivers()

        # Function space type for the mesh operations
        self.mesh_ops.func_space_type = 'scalar' \
            if self.wave_type == WaveType.ISOTROPIC_ACOUSTIC else 'vector'

        # Get boundaries
        boundaries = self.get_absorbing_boundaries()

        # Build the boundary ID mapping
        # TODO: Include the logic for hypershape layer from HABC
        # TODO: Create a flag for other domains that are not of type box
        if not (hasattr(self, 'abc_boundary_layer_shape')
                and hasattr(self.mesh_parameters, 'boundary_ids_map')
                and self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE):
            self.mesh_parameters.boundary_ids_map, \
                self.mesh_parameters.boundary_nodes_ids = \
                self.mesh_ops.mapping_boundary_ids(self.mesh, self.function_space,
                                                   boundaries, box_domain=True,
                                                   get_boundary_node_ids=True)

        # Get geometry parameters from mesh
        if self.mesh_ops.func_space_type == 'scalar' \
                and not hasattr(self.mesh_parameters, 'diam_mesh'):
            data_mesh = self.mesh_ops.representative_mesh_dimensions(self.mesh,
                                                                     self.function_space)
            self.mesh_parameters.diam_mesh = data_mesh[0]
            self.mesh_parameters.lmin = data_mesh[1]
            self.mesh_parameters.lmax = data_mesh[2]
            self.mesh_parameters.alpha = data_mesh[3]
            self.mesh_parameters.tol = data_mesh[4]

    def set_mesh(
            self,
            user_mesh=None,
            input_mesh_parameters=None,
    ):
        """
        Set the mesh for the solver.

        Args:
            user_mesh (optional): User-defined mesh. Defaults to None.
            mesh_parameters (optional): Parameters for generating a mesh.
            Defaults to None.
        """

        if input_mesh_parameters is None:
            input_mesh_parameters = {}

        super().set_mesh(
            user_mesh=user_mesh,
            input_mesh_parameters=input_mesh_parameters,
        )

        self.mesh = self.get_mesh()
        self._physical_parameters = PhysicalParameters()
        self.building_mesh_derived_parameters()

    def set_solver_parameters(self, parameters=None):
        """
        Set the solver parameters.

        Args:
            parameters (dict): A dictionary containing the solver parameters.

        Returns:
            None
        """
        if parameters is not None:
            self.solver_parameters = parameters
        elif parameters is None:
            self.solver_parameters = get_default_parameters_for_method(
                self.method
            )

    def get_spatial_coordinates(self):
        """
        Get the coordinates of the mesh.

        Parameters
        ----------
        None

        Returns
        -------
        mesh_z : `ufl.geometry.SpatialCoordinate`
            Symbolic coordinate z of the mesh object
        mesh_x: `ufl.geometry.SpatialCoordinate`
            Symbolic coordinate x of the mesh object
        mesh_y: `ufl.geometry.SpatialCoordinate`
            Symbolic coordinate y of the mesh object
        """
        if self.dimension == 2:
            return self.mesh_z, self.mesh_x
        elif self.dimension == 3:
            return self.mesh_z, self.mesh_x, self.mesh_y

    def set_initial_velocity_model(
        self,
        constant=None,
        conditional=None,
        velocity_model_function=None,
        expression=None,
        new_file=None,
        output=False,
        dg_velocity_model=True,
        fast_interpolate=False,
    ):
        """Method to define new user velocity model or file. It is optional.

        Parameters:
        -----------
        conditional:  (optional)
            Firedrake conditional object.
        velocity_model_function: Firedrake function (optional)
            Firedrake function to be used as the velocity model. Has to be in the same function space as the object.
        expression:  str (optional)
            If you use an expression, you can use the following variables:
            x, y, z, pi, tanh, sqrt. Example: "2.0 + 0.5*tanh((x-2.0)/0.1)".
            It will be interpoalte into either the same function space as the object or a DG0 function space
            in the same mesh.
        new_file:  str (optional)
            Name of the file containing the velocity model.
        output:  bool (optional)
            If True, outputs the velocity model to a pvd file for visualization.
        """
        # Resseting old velocity model
        self.initial_velocity_model = None
        self.initial_velocity_model_file = None
        # The registered physical parameters describe the model being replaced,
        # so they are dropped along with it. Whoever needs them next rebuilds
        # them, either through a forward solve or through
        # initialize_physical_parameters(); leaving them in place would hand
        # out the previous model's values.
        self._physical_parameters = PhysicalParameters()
        if new_file is not None:
            self.initial_velocity_model_file = new_file
        # If no mesh is set, we have to do it beforehand
        if self.mesh is None:
            self.set_mesh()

        if self.debug_output:
            output = True

        if conditional is not None:
            if dg_velocity_model:
                V = create_function_space(self.mesh, "DG0", 0)
            else:
                V = self.function_space
            vp = fire.Function(V, name="velocity")
            vp.interpolate(conditional)
            self.initial_velocity_model = vp
        elif expression is not None:
            V = self.function_space
            vp = eval_functions_to_ufl.generate_ufl_functions(
                self.mesh, expression, self.dimension)
            self.initial_velocity_model = fire.Function(
                V, name="velocity").interpolate(vp)

        elif velocity_model_function is not None:
            self.initial_velocity_model = velocity_model_function
        elif new_file is not None:
            self.initial_velocity_model_file = new_file
            self._initialize_model_parameters(fast_interpolate=fast_interpolate)  # TODO in PR206
        elif constant is not None:
            V = self.function_space
            vp = fire.Function(V, name="velocity")
            vp.interpolate(fire.Constant(constant))
            self.initial_velocity_model = vp
        else:
            raise ValueError(
                "Please specify either a conditional, expression, "
                "firedrake function or new file name (segy or hdf5)."
            )
        if output:
            SpyroEnsemble.write_vtk("initial_velocity_model.pvd", self.initial_velocity_model, name="velocity")

    def _map_sources_and_receivers(self):
        if self.source_type == "ricker":
            self.sources = Sources(self)
            self.sources.wave_type = self.wave_type
        self.receivers = Receivers(self)
        self.receivers.wave_type = self.wave_type

    @abstractmethod
    def _initialize_model_parameters(self):
        pass

    @abstractmethod
    def _create_function_space(self):
        pass

    def _build_function_space(self):
        self.function_space = self._create_function_space()
        function_space_type = check_function_space_type(self.function_space)

        if function_space_type == "scalar":
            self.scalar_function_space = self.function_space
        elif function_space_type == "mixed":
            scalar_function_space_type = check_function_space_type(self.function_space.sub(0))
            if scalar_function_space_type != "scalar":
                raise ValueError("Do not change mixed space order, use scalar first!!! (ノಠ益ಠ)ノ彡┻━┻")
            self.scalar_function_space = self.function_space.sub(0)
            self.vector_function_space = self.function_space.sub(1)
        elif function_space_type == "vector":
            self.vector_function_space = self.function_space

        quad_rule, k_rule, s_rule = quadrature_rules(self.function_space)
        self.quadrature_rule = quad_rule
        self.stiffness_quadrature_rule = k_rule
        self.surface_quadrature_rule = s_rule

    def get_and_set_maximum_dt(
        self,
        fraction: float = 0.7,
        estimate_max_eigenvalue: bool = False,
        method: str | None = None,
    ) -> float:
        """Calculate and set the maximum stable time step of the wave solver.

        By default, the largest eigenvalue is computed with SciPy on a single
        rank in serial, and distributed with SLEPc when the mesh is
        distributed.

        Parameters
        ----------
        fraction : float, optional
            Fraction of the estimated time step to use. Default is 0.7.
        estimate_max_eigenvalue : bool, optional
            Whether to estimate the maximum eigenvalue from the matrix
            diagonals instead of computing it. Same as `method="ANALYTICAL"`.
            Default is `False`.
        method : str, optional
            Method of `Modal_Solver` used for the largest eigenvalue, e.g.
            `"ANALYTICAL"`, `"ARNOLDI"` or `"KRYLOVSCH_CH"`. Default is
            `None`, which uses `"ANALYTICAL"` if `estimate_max_eigenvalue`,
            otherwise `"KRYLOVSCH_CH"` when the mesh is distributed and
            `"ARNOLDI"` in serial.

        Returns
        -------
        float
            The calculated maximum time step, also stored in `self.dt`.

        Raises
        ------
        ValueError
            If `estimate_max_eigenvalue` is `True` and `method` is neither
            `None` nor `"ANALYTICAL"`.
        """

        # Maximum timestep size
        if estimate_max_eigenvalue and method not in (None, "ANALYTICAL"):
            raise ValueError(
                "estimate_max_eigenvalue=True uses the ANALYTICAL method, which "
                f"conflicts with method={method!r}."
            )
        if method is None:
            if estimate_max_eigenvalue:
                method = "ANALYTICAL"
            elif self.function_space.mesh().comm.size > 1:
                method = "KRYLOVSCH_CH"
            else:
                method = "ARNOLDI"
        dt_solver = Modal_Solver(self.dimension, method=method, calc_max_dt=True)
        # The forms carry the material parameters, so no velocity is passed
        max_dt = dt_solver.estimate_timestep(
            None,
            self.function_space,
            self.final_time,
            quad_rule=self.quadrature_rule,
            fraction=fraction,
            forms=self.modal_weak_forms(),
        )
        self.dt = max_dt

        return max_dt

    @abstractmethod
    def modal_weak_forms(self) -> tuple[fire.Form, fire.Form]:
        """Build the stiffness and mass forms of the free-vibration problem.

        The largest generalized eigenvalue of these forms bounds the stable
        time step, so they must match the spatial operator of the wave
        physics.

        Returns
        -------
        a : firedrake.Form
            Stiffness form.
        m : firedrake.Form
            Mass form.
        """
        pass

    def get_mass_matrix_diagonal(self):
        """Builds a section of the mass matrix for debugging purposes."""
        A = fire.assemble(self.lhs, mat_type="aij")
        petsc_matrix = A.petscmat
        diagonal = petsc_matrix.getDiagonal()
        return diagonal.array

    def set_last_solve_as_real_shot_record(self):
        if self.current_time == 0.0:
            raise ValueError("No previous solve to set as real shot record.")
        self.real_shot_record = self.forward_solution_receivers

    @abstractmethod
    def _set_vstate(self, vstate):
        pass

    @abstractmethod
    def _get_vstate(self):
        pass

    @abstractmethod
    def _set_prev_vstate(self, vstate):
        pass

    @abstractmethod
    def _get_prev_vstate(self):
        pass

    @abstractmethod
    def _set_next_vstate(self, vstate):
        pass

    @abstractmethod
    def _get_next_vstate(self):
        pass

    # Managed attributes to access state variables in current, previous and next iteration
    vstate = property(fget=lambda self: self._get_vstate(),
                      fset=lambda self, value: self._set_vstate(value))
    prev_vstate = property(fget=lambda self: self._get_prev_vstate(),
                           fset=lambda self, value: self._set_prev_vstate(value))
    next_vstate = property(fget=lambda self: self._get_next_vstate(),
                           fset=lambda self, value: self._set_next_vstate(value))

    @abstractmethod
    def get_forward_solution_receivers(self):
        pass

    @abstractmethod
    def get_function(self):
        '''Returns the function (e.g., pressure or displacement) associated with
        the wave object without additional variables (e.g., PML variables)'''
        pass

    @abstractmethod
    def get_function_name(self):
        '''Returns the string representing the function of the wave object
        (e.g., "pressure" or "displacement")'''
        pass

    @property
    def point_source_in_form(self) -> bool:
        """Whether the time-step form injects the point source as a term.

        With vertex-only-mesh sources, every solver adds
        :meth:`Sources.source_term <spyro.sources.Sources.source_term>` to its
        time-step form; otherwise the source is written into
        ``rhs_no_pml_source()`` at each step.

        Returns
        -------
        bool
            ``True`` with a source and vertex-only meshes.
        """
        return self.sources is not None and self.use_vertex_only_mesh

    def update_source_expression(self, t):
        '''Update the source expression during wave propagation. This method must be
        implemented only by subclasses that make use of the source term'''
        pass

    @ensemble_propagator
    def wave_propagator(self, dt=None, final_time=None, source_nums=None):
        """
        Propagate the wave forward in time.
        Currently uses central differences.

        Parameters:
        -----------
        dt: Python 'float' (optional)
            Time step to be used explicitly. If not mentioned uses the default,
            that was estabilished in the wave object.
        final_time: Python 'float' (optional)
            Time which simulation ends. If not mentioned uses the default,
            that was estabilished in the wave object.
        source_nums: list of int (optional)
            List of source numbers to be simulated. If not mentioned, simulates all sources.

        Returns:
        --------
        usol: Firedrake 'Function'
            Wavefield at the final time.
        u_rec: numpy array
            Wavefield at the receivers across the timesteps.
        """
        if final_time is not None:
            self.final_time = final_time
        if dt is not None:
            self.dt = dt
        if source_nums is None:
            source_nums = [0]
        self.current_sources = source_nums
        _forward_time_integrator(self, source_nums)

    def _update_time_discretization(self) -> None:
        """Derive the time discretization and rebuild the source wavelet to match.
        """
        super()._update_time_discretization()
        if self.sources is not None:
            self.sources.update_wavelet(self)

    @property
    def field_logger(self) -> SimulationLogger:
        """Deprecated alias of `simulation_logger`.

        Returns
        -------
        SimulationLogger
            The logger of the fields, functionals and time of this solver.

        Warns
        -----
        DeprecationWarning
            Always, since `field_logger` was renamed to `simulation_logger`.
        """
        warnings.warn(
            "`field_logger` is deprecated, use `simulation_logger` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.simulation_logger

    @abstractmethod
    def rhs_no_pml(self):
        """
        Return the right-hand side Cofunction without PML DOFs (i.e., only
        the DOFs associated with the subspace of the original problem).
        """
        pass

    def reset_adjoint_state(self):
        """Reset the time-stepping registers used by the adjoint solve."""
        self.prev_vstate.assign(0.0)
        self.vstate.assign(0.0)
        self.next_vstate.assign(0.0)

        try:
            older_state = self.u_nm2
        except AttributeError:
            return

        if older_state is not None:
            older_state.assign(0.0)

    def get_adjoint_receiver_source_space(self):
        """Return the state-space component where receiver misfit is injected.

        Acoustic solvers inject the misfit into their scalar (pressure) space.
        Solvers without a dedicated scalar space (e.g. elastic) fall back to
        the full solution space.
        """
        try:
            get_scalar_space = self.get_scalar_function_space
        except AttributeError:
            # Solver does not expose a scalar space (e.g. elastic).
            return self.function_space
        try:
            return get_scalar_space()
        except ValueError:
            # Acoustic solver whose scalar space has not been created yet.
            return self.function_space

    def set_forward_residual_form(
        self, residual_form, live_states, state_space=None,
        state_name="residual state",
    ):
        """Expose a forward residual for UFL adjoint differentiation.

        The residual is rewritten with formal state ``Function`` objects that
        are independent of the live time-stepping registers.  During adjoint
        replay these formal states are assigned from the stored forward
        solution before differentiating

            R(u^{n+1}, u^n, u^{n-1}; m)

        with respect to the state and control parameters.

        Parameters
        ----------
        residual_form : ufl.Form
            Forward time-step residual form.
        live_states : tuple
            Objects representing ``u^{n+1}``, ``u^n`` and ``u^{n-1}`` in
            ``residual_form``.
        state_space : firedrake.FunctionSpace, optional
            Space for the formal residual states.  If omitted, the space is
            inferred from the first live state.
        state_name : str, optional
            Base name used for the formal residual state functions.

        Notes
        -----
        This currently assumes a three-level central-difference residual,
        ``R(u^{n+1}, u^n, u^{n-1}; m)``, hence exactly three ``live_states``.
        Other integrators (Newmark, Runge-Kutta, staggered leapfrog, schemes
        with memory) would need a different number of formal states and a
        matching adjoint advance; see ``docs/GENERALIZED_UFL_ADJOINT_NOTES.md``
        (section 7).
        """
        if len(live_states) != 3:
            raise ValueError("Expected live states (np1, n, nm1).")

        if state_space is None:
            try:
                state_space = live_states[0].function_space()
            except AttributeError as exc:
                raise ValueError(
                    "state_space is required when it cannot be inferred from "
                    "the first live state."
                ) from exc

        residual_states = (
            fire.Function(state_space, name=f"{state_name} t+dt"),
            fire.Function(state_space, name=state_name),
            fire.Function(state_space, name=f"{state_name} t-dt"),
        )
        self.forward_residual_states = residual_states
        self.forward_residual_form = fire.replace(
            residual_form,
            dict(zip(live_states, residual_states)),
        )

    def get_adjoint_source(self):
        """Return the cofunction used as the adjoint equation source.

        ``source_function`` is reserved for the forward problem. This method
        returns a distinct cofunction used by the adjoint problem, with the same
        dual space by default.
        """
        if self.adjoint_source_function is None:
            self.adjoint_source_function = fire.Cofunction(
                self.source_function.function_space()
            )
        return self.adjoint_source_function

    def set_adjoint_source(self, misfit_form):
        """Assign the misfit form into the adjoint source space.

        Parameters
        ----------
        misfit_form : firedrake.Cofunction
            Cofunction representing the derivative of the misfit functional with
            respect to the wave state.
        """
        adjoint_source = self.get_adjoint_source()
        if adjoint_source.function_space() == misfit_form.function_space():
            adjoint_source.assign(misfit_form)
            return

        # ``sub(0)`` only makes sense on a mixed (e.g. PML) adjoint source.
        # On a non-mixed source it fails in a backend-dependent way, so the
        # broad catch is intentional: translate any such failure into a single
        # clear "incompatible spaces" error.
        try:
            adjoint_source_component = adjoint_source.sub(0)
        except (AttributeError, IndexError, ValueError) as exc:
            raise ValueError(
                "Misfit form space is incompatible with the adjoint source "
                "space."
            ) from exc

        if adjoint_source_component.function_space() != misfit_form.function_space():
            raise ValueError(
                "Misfit form space is incompatible with the first component of "
                "the adjoint source space."
            )

        adjoint_source.assign(0.0)
        adjoint_source_component.assign(misfit_form)

    def set_material_properties(self, *args, **kwargs):
        """Wrapper for material_properties_io.set_material_property."""
        return material_properties_io.set_material_property(
            self,
            *args,
            **kwargs
        )

    def set_material_property(self, *args, **kwargs):
        """Backward-compatible alias for set_material_properties."""
        return self.set_material_properties(*args, **kwargs)

    @property
    def store_forward_time_steps(self):
        return self._store_forward_time_steps

    @store_forward_time_steps.setter
    def store_forward_time_steps(self, value):
        self._store_forward_time_steps = value

    def enable_automated_adjoint(
        self, control_parameters=None, checkpointing: bool = False,
        snapshots: int | None = None,
        gc_timestep_frequency: int | None = None
    ) -> None:
        """Enable the automated-adjoint solver.

        The parameters to differentiate with respect to are resolved here,
        against the physical parameters the equation is currently written in,
        so an invalid selection fails before any adjoint state exists.

        Parameters
        ----------
        control_parameters : enum.Enum or iterable of enum.Enum, optional
            Physical parameters to differentiate with respect to. ``None``
            takes every parameter the equation offers. Names the equation
            does not carry as independent fields are rejected. Solvers whose
            medium admits more than one set of parameters offer
            ``set_physical_parameterization`` to change which ones do.
        checkpointing : bool, optional
            Whether to manage the tape with a checkpoint schedule. ``False``
            (the default) keeps every forward step on the tape, as before.
        snapshots : int, optional
            How many checkpointing units to keep in RAM, which is also how
            spyro chooses the schedule. ``None`` (the default) keeps every
            time step in memory and never recomputes. An integer keeps
            only that many checkpoints and recomputes the forward in between,
            turning :math:`O(n_t)` memory into :math:`O(\\text{snapshots})` at
            the cost of extra forward work. Requires ``checkpointing=True``.
        gc_timestep_frequency : int, optional
            Run a garbage collection every this many time steps. Reference
            cycles can keep checkpoints alive past the point the schedule
            intended, so collecting periodically lowers the peak memory.
            ``None`` (the default) disables it.

        See Also
        --------
        spyro.solvers.automatic_differentiation_solver.AutomatedAdjoint :
            Which schedule each setting selects, when to prefer one over the
            other, and the references behind them.

        Returns
        -------
        None
            The solver is configured in place.

        Raises
        ------
        ValueError
            If the mesh has not been set, so a control cannot be a field.

        Notes
        -----
        The checkpoint schedule is *not* created here; only the intent is
        stored. It is built at the start of each forward solve.
        """
        self.store_forward_time_steps = False
        # A taped forward is checkpointed by the tape's own schedule, not by
        # the replay the UFL-derived adjoint may have left configured.
        self.enable_checkpointing(None)
        self.enable_compute_functional(
            mode=FunctionalEvaluationMode.PER_TIMESTEP
        )
        self.adjoint_type = AdjointType.AUTOMATED_ADJOINT
        self.use_vertex_only_mesh = True
        self._initialize_model_parameters()
        if self.mesh is None:
            raise ValueError(
                "Mesh must be set before enabling the automated adjoint: "
                "a control has to be a field.",
            )
        # Resolve the selection first: an invalid one must fail before any
        # adjoint state exists to be left half-built.
        controls = self.physical_parameters.select(control_parameters)
        # ``self.comm`` is the Firedrake ``Ensemble`` distributing the shots
        # across ensemble members. It is forwarded to ``AutomatedAdjoint`` so
        # that the reduced functional is built as an
        # ``EnsembleReducedFunctional``, summing the per-shot functionals and
        # gradients over the ensemble communicator.
        self.automated_adjoint = AutomatedAdjoint(
            self.comm,
            controls,
            checkpointing=checkpointing,
            snapshots=snapshots,
            gc_timestep_frequency=gc_timestep_frequency,
        )
        self.functional_value = None
        self.misfit = None

    def enable_implemented_adjoint(
        self,
        adjoint_type=AdjointType.IMPLEMENTED_ADJOINT,
        control_parameters=None,
    ):
        """Switch the solver into an implemented-adjoint mode.

        Side effects, required before a backward/gradient solve:

        - selects the requested implemented :class:`AdjointType`;
        - stores the forward field at every gradient-sampling step
          (``store_forward_time_steps``) so the adjoint replay can reassign it;
        - for the UFL-derived backend, enables the vertex-only-mesh receiver
          path and forces functional evaluation to ``PER_TIMESTEP``.

        Parameters
        ----------
        adjoint_type : AdjointType, optional
            Implemented adjoint variant.
        control_parameters : enum.Enum or iterable of enum.Enum, optional
            Physical parameters the UFL-derived gradient is taken with
            respect to, as in :meth:`enable_automated_adjoint`. When omitted,
            an earlier selection is kept; with none, every independent
            physical parameter is a control.
        """
        if not adjoint_type.is_implemented:
            raise ValueError(
                "enable_implemented_adjoint requires an implemented adjoint "
                "AdjointType.",
            )
        self.adjoint_type = adjoint_type
        if control_parameters is not None:
            self.implemented_adjoint_control_parameters = control_parameters
        self.store_forward_time_steps = True
        if (
            adjoint_type.implemented_derivation
            is ImplementedAdjointDerivation.UFL_DIFFERENTIATION
        ):
            self.use_vertex_only_mesh = True
            if (
                self.functional_evaluation_mode
                is not FunctionalEvaluationMode.PER_TIMESTEP
            ):
                self.enable_compute_functional(
                    mode=FunctionalEvaluationMode.PER_TIMESTEP
                )

    def _prepare_implemented_adjoint(
        self, misfit=None, forward_solution=None,
        adjoint_type=AdjointType.IMPLEMENTED_ADJOINT,
    ):
        """Enable the implemented adjoint and ensure misfit + forward solution.

        Shared ``gradient_solve`` preamble for the acoustic and elastic
        solvers. It turns on the implemented-adjoint bookkeeping, stores the
        supplied ``misfit``, makes sure a stored forward solution is available,
        and, when no misfit was given, falls back to
        ``real_shot_record - forward_solution_receivers``.

        Parameters
        ----------
        misfit : optional
            Precomputed receiver misfit. If ``None`` it is derived from the
            stored real shot record.
        forward_solution : optional
            Stored forward solution to reuse. If ``None`` and none is stored,
            a fresh forward solve is run.
        adjoint_type : AdjointType, optional
            Implemented adjoint variant to use.
        """
        self.enable_implemented_adjoint(
            adjoint_type=adjoint_type,
        )
        if misfit is not None:
            self.misfit = misfit

        if forward_solution is not None:
            self.forward_solution = forward_solution
        elif not self.forward_solution and self.checkpoint_manager is None:
            # Only re-run when ``self.forward_solution`` is empty — either it
            # was never run, or it ran before ``enable_implemented_adjoint()``
            # (so ``store_forward_time_steps`` was False and nothing was
            # stored).
            #
            # IMPORTANT: for the multi-source FWI path, ``ensemble_gradient``
            # invokes ``gradient_solve`` once per source after
            # ``switch_serial_shot`` loads that source's stored forward
            # solution into ``self.forward_solution``. Calling
            # ``forward_solve()`` here would discard the per-source data and
            # run a fresh (multi-source) ensemble forward solve, leaving the
            # backward propagator with the wrong forward state and producing an
            # incorrect gradient.
            if misfit is None:
                self.forward_solve()
            else:
                functional_mode = self.functional_evaluation_mode
                self._functional_evaluation_mode = None
                try:
                    self.forward_solve()
                finally:
                    self._functional_evaluation_mode = functional_mode

        if self.misfit is None:
            if self.real_shot_record is None:
                raise ValueError(
                    "Please load or calculate a real shot record first"
                )
            self.misfit = (
                self.real_shot_record - self.forward_solution_receivers
            )

    @property
    def forward_solution_receivers(self):
        return self._forward_solution_receivers

    @forward_solution_receivers.setter
    def forward_solution_receivers(self, value):
        self._forward_solution_receivers = value

    def enable_compute_functional(
        self, mode=FunctionalEvaluationMode.AFTER_SOLVE
    ):
        """Enable functional evaluation during forward solves.

        Parameters:
        -----------
        mode: FunctionalEvaluationMode, optional
            The mode in which to evaluate the functional.
            Default is :attribute:`FunctionalEvaluationMode.AFTER_SOLVE`.
        """
        # Create the Wave attributes required to compute functional.
        self.functional_evaluation_mode = mode

    @property
    def functional_evaluation_mode(self):
        """Get the current functional evaluation mode."""
        try:
            return self._functional_evaluation_mode
        except AttributeError:
            return None

    @functional_evaluation_mode.setter
    def functional_evaluation_mode(self, mode: FunctionalEvaluationMode):
        if not isinstance(mode, FunctionalEvaluationMode):
            raise ValueError(
                f"Invalid functional evaluation mode: {mode}. "
                f"Expected an instance of FunctionalEvaluationMode enum."
            )
        self._functional_evaluation_mode = mode
        self.functional_value = None
        self.misfit = None

    def mesh_manager(self):
        """Create the mesh operations manager for the wave solver."""

        # Domain dimensions
        domain_dim = self.domain_dimensions()

        if self.abc_active:  # If ABC scheme is used
            from ..meshing.meshing_habc import HABCMesh
            self.mesh_ops = HABCMesh(domain_dim, dimension=self.dimension,
                                     quadrilateral=self.mesh_parameters.quadrilateral)

        else:  # If no ABC scheme is used
            from ..meshing.meshing_operations import MeshOps
            self.mesh_ops = MeshOps(domain_dim, dimension=self.dimension,
                                    quadrilateral=self.mesh_parameters.quadrilateral)

    def layer_manager(self):
        """Return the layer operations manager for the wave solver."""

        # Domain dimensions
        domain_dim = self.domain_dimensions()

        # Timestep of the simulation. It is `None` if the response is not 'transient'.
        time_step = None if self.analysis != "transient" else self.dt

        if self.abc_type == AbsorbingBCsType.PML:  # PML
            from ..pml.pml_nsnc import PMLLayer
            self.layer_ops = PMLLayer(domain_dim, frequency=self.frequency,
                                      dt=time_step, dimension=self.dimension,
                                      quadrilateral=self.mesh_parameters.quadrilateral,
                                      func_space_type=self.mesh_ops.func_space_type,
                                      abc_reference_freq=self.abc_reference_freq,
                                      output_folder=self.output_folder, comm=self.comm)

        if self.abc_type == AbsorbingBCsType.HYBRID:  # HABC
            from ..habc.habc import HABCLayer
            self.layer_ops = HABCLayer(domain_dim, frequency=self.frequency,
                                       dt=time_step, dimension=self.dimension,
                                       quadrilateral=self.mesh_parameters.quadrilateral,
                                       func_space_type=self.mesh_ops.func_space_type,
                                       abc_boundary_layer_shape=self.abc_boundary_layer_shape,
                                       abc_reference_freq=self.abc_reference_freq,
                                       abc_degree_type=self.abc_degree_type,
                                       abc_deg_layer=self.abc_deg_layer,
                                       output_folder=self.output_folder, comm=self.comm)

        # Identifier for the current case study
        if self.abc_type in [AbsorbingBCsType.PML, AbsorbingBCsType.HYBRID]:
            self.case_abc = self.layer_ops.case_abc
            self.path_save = self.layer_ops.path_save
            self.path_case_abc = self.layer_ops.path_case_abc

    @abstractmethod
    def gradient_solve(self, guess=None, misfit=None, forward_solution=None):
        """Compute an adjoint gradient for inversion.

        Concrete wave solvers override this method when they provide the
        adjoint-state machinery required by FWI. The base implementation raises
        because a generic ``Wave`` does not define the physical model-specific
        gradient equation.

        Parameters
        ----------
        guess : firedrake.Function, optional
            Control value used by solvers that accept an explicit guess.
        misfit : array_like, optional
            Difference between observed and simulated receiver data.
        forward_solution : firedrake.Function, optional
            Forward wavefield used by adjoint solvers that need it explicitly.

        Returns
        -------
        firedrake.Function
            Gradient of the objective functional with respect to the active
            control.

        Raises
        ------
        NotImplementedError
            Always raised by the base class.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement gradient_solve().",
        )

    @property
    def physical_parameters(self):
        """Return the physical parameters of the wave equation being solved.

        These are the material fields the solver reads: the velocity model
        for an acoustic medium; density, the Lame parameters and the two
        wave speeds for an isotropic elastic one, where the variational form
        reads the moduli and the absorbing boundary conditions read the
        speeds. Solvers declare them while initializing their material
        properties.

        A wave solver knows only about physical parameters. Which of them an
        inversion treats as unknowns is a property of the inversion, not of
        the wave equation, and is held by
        :class:`~spyro.solvers.inversion.FullWaveformInversion`.

        Returns
        -------
        PhysicalParameters
            Set of parameter names, mapping each name to its field.

        Raises
        ------
        ValueError
            If the solver has not initialized its material properties yet.

        Examples
        --------
        >>> wave.physical_parameters
        PhysicalParameters({p_wave_velocity})
        >>> {"p_wave_velocity"} <= wave.physical_parameters
        True
        """
        try:
            parameters = self._physical_parameters
        except AttributeError:
            parameters = PhysicalParameters()
        if not parameters:
            raise ValueError(
                "Physical parameters have not been set. Please ensure that "
                "the wave solver has been properly initialized and that "
                "physical parameters have been defined."
            )
        return parameters

    def initialize_physical_parameters(self):
        """Build the physical parameters of the wave equation from the model input.

        The forward solve does this on its own, so this is only needed to read
        the physical parameters of a solver that has not run yet.

        Returns
        -------
        PhysicalParameters
            The initialized physical parameters.
        """
        self._initialize_model_parameters()
        return self.physical_parameters
