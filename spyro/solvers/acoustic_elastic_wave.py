from collections.abc import Callable

import firedrake as fire
import numpy as np
import ufl
from pyadjoint import stop_annotating

from .wave import Wave
from .acoustic_elastic_solver_no_pml import construct_acoustic_elastic, voigt_strain
from .acoustic_solver_construction_no_pml import velocity_fluid
from ..utils.typing import (
    AdjointType,
    ElasticMaterialParameter,
    FluidMaterialParameter,
    override,
    RieszMapType,
    WaveType,
)
from ..utils.physical_parameters import PhysicalParameters
from ..domains.space import create_function_space
from ..domains.quadrature import lumped_surface_quadrature_rule, quadrature_rules
from ..receivers.Receivers import Receivers
from ..io.segy_io import read_segy_velocity_model
from ..version_control import boundary_facet_markers, offloading
from spyro.solvers.elastic_wave.tensor_computation import (
    C_isotropic_tensor,
    C_tti_tensor,
    C_vti_tensor,
    Gamma_isotropic,
    Gamma_TTI,
    Gamma_VTI,
    create_strain_space,
)


def _extract_interface_markers(parent_mesh, child_mesh):
    parent_exterior = {int(m) for m in boundary_facet_markers(parent_mesh)}
    child_exterior = {int(m) for m in boundary_facet_markers(child_mesh)}
    return tuple(sorted(child_exterior - parent_exterior))


def _material_field(
    space: fire.functionspaceimpl.WithGeometry,
    parameter: FluidMaterialParameter | ElasticMaterialParameter,
    value: (
        float
        | fire.Constant
        | ufl.core.expr.Expr
        | Callable[[fire.MeshGeometry], ufl.core.expr.Expr]
    ),
) -> fire.Function:
    """Return a material parameter as a field on the submesh of its medium.

    Parameters
    ----------
    space : firedrake.functionspaceimpl.WithGeometry
        Scalar space on the fluid or on the solid submesh.
    parameter : FluidMaterialParameter or ElasticMaterialParameter
        Parameter the field carries, which also names it.
    value : float, firedrake.Constant, ufl.core.expr.Expr or callable
        Value read from the model: a number or ``Constant`` for a homogeneous
        medium; for a heterogeneous one, a field or expression on the submesh,
        or a callable that takes the submesh and returns one, since the
        submeshes only exist once the solver has built them.

    Returns
    -------
    firedrake.Function
        A new field in ``space`` holding ``value``.
    """
    field = fire.Function(space, name=parameter.value)
    if np.isscalar(value) or isinstance(value, fire.Constant):
        return field.assign(value)
    if callable(value) and not isinstance(value, ufl.core.expr.Expr):
        value = value(space.mesh())
    return field.interpolate(value)


def _sample_receivers(
    receivers: Receivers, field: fire.Function, missing: float | np.ndarray
) -> list:
    """Evaluate a field at the receivers, marking receivers off this rank.

    Parameters
    ----------
    receivers : Receivers
        The receivers located in the function space of ``field``.
    field : firedrake.Function
        The field to evaluate, on the fluid or on the solid submesh.
    missing : float or numpy.ndarray
        The value given to receivers that are not on this rank.

    Returns
    -------
    list
        One value per receiver: a float for a scalar field and an array for a
        vector field.
    """
    data = field.dat.data_ro_with_halos
    if data.shape[0] == 0:
        return [missing] * receivers.number_of_points
    values = receivers.interpolate(data)
    return [
        missing if receivers.is_local[rid] is None else value
        for rid, value in enumerate(values)
    ]


def _assign_by_subfunction(target: fire.Function, source: fire.Function) -> None:
    """Copy ``source`` into ``target`` one subfunction at a time.

    Parameters
    ----------
    target : firedrake.Function
        The mixed function that receives the values.
    source : firedrake.Function
        The mixed function whose values are copied.

    Returns
    -------
    None
        ``target`` is updated in place.

    Notes
    -----
    On GPU, ``Function.assign`` on a mixed function is much slower than one
    ``assign`` per subfunction. Each subfunction ``assign`` is still a
    Firedrake ``assign``, so it is recorded by pyadjoint when annotating.
    """
    for target_sub, source_sub in zip(
        target.subfunctions, source.subfunctions, strict=True
    ):
        target_sub.assign(source_sub)


class AcousticElasticWave(Wave):
    """Acoplamento fluido-sólido (formulação P - u_s)."""

    #: The material parameters of both media: the fluid ones live on the fluid
    #: submesh and the elastic ones on the solid submesh.
    _physical_parameter_names = frozenset(FluidMaterialParameter) | frozenset(
        ElasticMaterialParameter
    )

    def __init__(self, dictionary, comm=None):
        self.fluid_id = 1
        self.solid_id = 2
        self.interface_z = dictionary["mesh"].get("interface_z", None)
        self.record_fluid_displacement = False
        self.fluid_displacement_history = []
        self.fluid_acceleration = None
        self._fluid_receiver_evaluator = None
        self._vf_normal = None
        self._uf_normal = None

        super().__init__(dictionary, comm=comm)
        self.wave_type = WaveType.NONE

        self.field_logger.add_field(
            "displacement", "SolidDisplacement", lambda: self.X_n.sub(1)
        )

        self.p_equivalent_space = fire.FunctionSpace(
            self.submesh_solid, "CG", self.degree
        )
        self.p_equivalent_function = fire.Function(
            self.p_equivalent_space, name="EquivalentPressure"
        )
        self.field_logger.add_field(
            "p_equivalent", "EquivalentPressure", self._compute_p_equivalent
        )

        self.sigma_zz_space = fire.FunctionSpace(self.submesh_solid, "CG", self.degree)
        self.sigma_zz_function = fire.Function(self.sigma_zz_space, name="SigmaZZ")
        self.field_logger.add_field("sigma_zz", "SigmaZZ", self._compute_sigma_zz)

        self.K = None
        self.rho_fluid = None
        self.c = None
        self.rho = None
        self.c_p = None
        self.lmbda = None
        self.mu = None
        self.body_forces = None
        self.theta = None
        self.phi = None
        self.Elastic_C = None
        self.c_s = None

        # GSLS viscoelastic solid, set up as in the pure elastic solvers.
        self.viscoelastic = dictionary.get("viscoelastic", False)
        self.Q_vp = None
        self.Q_vs = None
        self.Q_epsilon = None
        self.Q_delta = None
        self.Q_gamma = None
        self.Gamma = None
        self.strain_space = None
        self.y_list = []
        self.omega_list = []
        self.zeta_list = []
        self.zeta_a = []
        self.zeta_b = []
        self.eps_n = None
        self.eps_interp = None

        self._setup_snapshots(dictionary)

    # ------------------------------------------------------------------
    # Mesh, submeshes and measures
    # ------------------------------------------------------------------
    def _cell_centers(self):
        V = fire.VectorFunctionSpace(self.mesh, "DG", 0)
        centers = fire.Function(V).interpolate(fire.SpatialCoordinate(self.mesh))
        return centers.dat.data_ro_with_halos

    def _fluid_cells(self):
        mesh_dict = self.input_dictionary["mesh"]
        centers = self._cell_centers()
        z, x = centers[:, 0], centers[:, 1]

        if mesh_dict.get("mesh_type") == "firedrake_mesh":
            if self.interface_z is None:
                raise ValueError(
                    "dictionary['mesh']['interface_z'] must be set for "
                    "mesh_type='firedrake_mesh'."
                )
            return z >= self.interface_z

        # 3D binary model
        if self.dimension == 3 and mesh_dict.get("segy_velocity_model", "").endswith(".bin"):
            y = centers[:, 2]
            nz = mesh_dict["segy_nz"]
            nx = mesh_dict["segy_nx"]
            ny = mesh_dict["segy_ny"]
            lz = mesh_dict["length_z"]
            lx = mesh_dict["length_x"]
            ly = mesh_dict["length_y"]
            vp3d = np.fromfile(
                mesh_dict["segy_velocity_model"],
                dtype=">f4"
            ).reshape(nz, nx, ny)
            iz = np.clip(np.rint((z + lz) / lz * (nz - 1)).astype(int), 0, nz - 1)
            ix = np.clip(np.rint(x / lx * (nx - 1)).astype(int), 0, nx - 1)
            iy = np.clip(np.rint(y / ly * (ny - 1)).astype(int), 0, ny - 1)
            return np.isclose(vp3d[iz, ix, iy], mesh_dict["water_search_value"], rtol=1e-5)

        # 2D SEG-Y (original path)
        vp, nz, nx = read_segy_velocity_model(mesh_dict["segy_velocity_model"])
        lz, lx = mesh_dict["length_z"], mesh_dict["length_x"]
        iz = np.clip(np.rint((z + lz) / lz * (nz - 1)).astype(int), 0, nz - 1)
        ix = np.clip(np.rint(x / lx * (nx - 1)).astype(int), 0, nx - 1)
        return np.isclose(vp[iz, ix], mesh_dict["water_search_value"], rtol=1e-5)

    def _has_region_tags(self):
        dm = self.mesh.topology_dm
        ids = set()
        if dm.hasLabel("Cell Sets"):
            ids = {int(i) for i in dm.getLabelIdIS("Cell Sets").indices}
        ids = set().union(*self.mesh.comm.allgather(ids))
        return {self.fluid_id, self.solid_id} <= ids

    def _mark_mesh_regions(self):
        is_fluid = self._fluid_cells()
        dq0 = fire.FunctionSpace(self.mesh, "DG", 0)
        for region_id, mask in ((self.fluid_id, is_fluid), (self.solid_id, ~is_fluid)):
            indicator = fire.Function(dq0)
            indicator.dat.data_with_halos[:] = mask
            self.mesh.mark_entities(indicator, region_id, label_name=self.region_label)

    def _build_submeshes(self):
        dim = self.dimension
        # Named so that fields written per mesh, such as the fluid and solid
        # controls of an inversion, go to files named after their medium.
        self.submesh_fluid = fire.Submesh(
            self.mesh, dim, self.fluid_id, label_name=self.region_label, name="fluid"
        )
        self.submesh_solid = fire.Submesh(
            self.mesh, dim, self.solid_id, label_name=self.region_label, name="solid"
        )

        for sub in (self.submesh_fluid, self.submesh_solid):
            z = sub.coordinates.dat.data_with_halos[:, 0]
            if z.size and z.max() > 1e-12:
                z *= -1.0

        iface_fluid = _extract_interface_markers(self.mesh, self.submesh_fluid)
        iface_solid = _extract_interface_markers(self.mesh, self.submesh_solid)
        assert (
            iface_fluid == iface_solid
        ), f"Inconsistent interface markers: {iface_fluid} vs {iface_solid}"
        self.interface_id = iface_solid[0] if len(iface_solid) == 1 else iface_solid

    def _build_measures(self):
        self.dx_fluid = fire.Measure("dx", domain=self.submesh_fluid)
        self.dx_solid = fire.Measure("dx", domain=self.submesh_solid)
        self.ds_int = fire.Measure(
            "ds",
            domain=self.submesh_fluid,
            intersect_measures=(fire.Measure("ds", self.submesh_solid),),
        )
        self.n_f = fire.FacetNormal(self.submesh_fluid)
        self.n_s = fire.FacetNormal(self.submesh_solid)
        check = fire.assemble(
            fire.dot(self.n_s + self.n_f, self.n_s + self.n_f)
            * self.ds_int(self.interface_id)
        )
        assert check < 1e-12, f"Inconsistent interface normals: {check}"
        self._print_boundary_info()

    def _print_boundary_info(self):
        for name, submesh in [
            ("fluid", self.submesh_fluid),
            ("solid", self.submesh_solid),
        ]:
            markers = boundary_facet_markers(submesh).tolist()
            ext_markers = [m for m in markers if m != self.interface_id]
            x = fire.SpatialCoordinate(submesh)
            for m in ext_markers:
                length = fire.assemble(fire.Constant(1) * fire.ds(m, domain=submesh))
                cz = fire.assemble(x[0] * fire.ds(m, domain=submesh)) / length
                cx = fire.assemble(x[1] * fire.ds(m, domain=submesh)) / length
                print(f"{name} marker {m}: centroid z={cz:.3f}, x={cx:.3f}, length={length:.4f}")

    @override
    def _create_function_space(self):
        if self.input_dictionary["mesh"].get("mesh_file") or self._has_region_tags():
            self.region_label = None
        else:
            self.region_label = "fluid_solid_regions"
            self._mark_mesh_regions()

        self._build_submeshes()
        self._build_measures()

        self.fluid_function_space = create_function_space(
            self.submesh_fluid, self.method, self.degree, dim=1
        )
        self.solid_function_space = create_function_space(
            self.submesh_solid, self.method, self.degree, dim=self.dimension
        )
        self.scalar_function_space = self.fluid_function_space
        self.vector_function_space = self.solid_function_space
        return self.fluid_function_space * self.solid_function_space

    @override
    def _build_function_space(self):
        self.function_space = self._create_function_space()
        self._setup_quadrature_rules()

    def _setup_quadrature_rules(self):
        (
            self.quadrature_rule_fluid,
            self.stiffness_quadrature_rule_fluid,
            self.surface_quadrature_rule_fluid,
        ) = quadrature_rules(self.fluid_function_space)
        for qr in (
            self.quadrature_rule_fluid,
            self.stiffness_quadrature_rule_fluid,
            self.surface_quadrature_rule_fluid,
        ):
            qr["domain"] = self.submesh_fluid

        (
            self.quadrature_rule_solid,
            self.stiffness_quadrature_rule_solid,
            self.surface_quadrature_rule_solid,
        ) = quadrature_rules(self.solid_function_space)
        for qr in (
            self.quadrature_rule_solid,
            self.stiffness_quadrature_rule_solid,
            self.surface_quadrature_rule_solid,
        ):
            qr["domain"] = self.submesh_solid

        # Boundary rules of the non-reflecting boundary terms in the unknown
        self.lumped_surface_quadrature_rule_fluid = lumped_surface_quadrature_rule(
            self.fluid_function_space
        )
        self.lumped_surface_quadrature_rule_fluid["domain"] = self.submesh_fluid
        self.lumped_surface_quadrature_rule_solid = lumped_surface_quadrature_rule(
            self.solid_function_space
        )
        self.lumped_surface_quadrature_rule_solid["domain"] = self.submesh_solid

    def _setup_solid_receivers(self):
        solid_locs = self.input_dictionary["acquisition"].get(
            "solid_receiver_locations"
        )
        self.solid_receiver_history = []
        if not solid_locs:
            self.solid_receivers = None
            return

        saved_locs, saved_n = self.receiver_locations, self.number_of_receivers
        self.receiver_locations = solid_locs
        self.number_of_receivers = len(solid_locs)
        self.delta_projector_sub_index = 1
        self.solid_receivers = Receivers(self)
        self.delta_projector_sub_index = 0
        self.receiver_locations = saved_locs
        self.number_of_receivers = saved_n

    @override
    def _map_sources_and_receivers(self) -> None:
        """Map the sources and the fluid receivers onto the fluid field.

        Both sit in the fluid and act on the scalar pressure, so they are
        handled as acoustic ones.

        Returns
        -------
        None
            ``self.sources`` and ``self.receivers`` are set in place.
        """
        super()._map_sources_and_receivers()
        if self.sources is not None:
            self.sources.wave_type = WaveType.ISOTROPIC_ACOUSTIC
        self.receivers.wave_type = WaveType.ISOTROPIC_ACOUSTIC

    # =====BEGIN TEMPORARY=====
    @override
    def building_mesh_derived_parameters(self):
        coodinates = self.mesh_ops._set_spatial_coordinates(self.mesh)
        self.mesh_z, self.mesh_x = coodinates[0], coodinates[1]
        if self.dimension == 3:
            self.mesh_y = coodinates[2]
        self._build_function_space()
        self._setup_solid_receivers()
        self._map_sources_and_receivers()
        self.mesh_ops.func_space_type = "mixed"
        self.mesh_parameters.boundary_idx_map = {}

    # ======END TEMPORARY======

    # ------------------------------------------------------------------
    # Parameters and building
    # ------------------------------------------------------------------
    @override
    def _initialize_model_parameters(self) -> None:
        """Initialize the fluid and solid material parameters.

        Every material parameter is a field on the submesh of its medium and
        is registered as a physical parameter of the equation, so any of
        them can be selected as a control of the automated adjoint.

        - Fluid, on the fluid submesh: the density, which the interface
          condition needs, with either the wave speed or the bulk modulus,
          from which the wave speed is then computed.
        - Solid, on the solid submesh: density and the P- and S-wave
          velocities are independent fields, and the Lame parameters are UFL
          expressions of them.

        The anisotropy (Thomsen) parameters and the quality factors are read
        as scalars.

        Returns
        -------
        None
            The material parameters are assigned on ``self``.

        Raises
        ------
        ValueError
            If the model does not give the fluid density, or gives an
            ambiguous or incomplete set of fluid parameters.

        Notes
        -----
        This runs more than once: the forward solve and the automated adjoint
        both call it. The model is read only on the first call, so the fields
        the assembled forms and the adjoint refer to are not replaced
        afterwards.
        """
        if self._physical_parameters:
            return

        synthetic_data = self.input_dictionary.get("synthetic_data", {})
        if synthetic_data.get(FluidMaterialParameter.DENSITY.value) is None:
            raise ValueError(
                "The coupled fluid-solid wave needs 'density_fluid': the "
                "fluid density enters the interface condition."
            )
        fluid_space = self.scalar_function_space
        solid_space = create_function_space(
            self.submesh_solid, self.method, self.degree, dim=1
        )

        def fluid_field(parameter: FluidMaterialParameter) -> fire.Function | None:
            """Return the field of an optional fluid parameter.

            Parameters
            ----------
            parameter : FluidMaterialParameter
                Parameter to read, keyed in the model by its value.

            Returns
            -------
            firedrake.Function or None
                The parameter as a field, or ``None`` if the model does not
                give it.
            """
            value = synthetic_data.get(parameter.value)
            if value is None:
                return None
            return _material_field(fluid_space, parameter, value)

        self.K = fluid_field(FluidMaterialParameter.BULK_MODULUS)
        self.rho_fluid = fluid_field(FluidMaterialParameter.DENSITY)
        self.c = fluid_field(FluidMaterialParameter.P_WAVE_VELOCITY)

        self.rho = _material_field(
            solid_space,
            ElasticMaterialParameter.DENSITY,
            synthetic_data["density_solid"],
        )
        self.c_p = _material_field(
            solid_space,
            ElasticMaterialParameter.P_WAVE_VELOCITY,
            synthetic_data["p_wave_velocity"],
        )
        self.c_s = _material_field(
            solid_space,
            ElasticMaterialParameter.S_WAVE_VELOCITY,
            synthetic_data["s_wave_velocity"],
        )
        self.mu = self.rho * self.c_s**2
        self.lmbda = self.rho * self.c_p**2 - 2.0 * self.mu

        add = self._physical_parameters.add
        add(FluidMaterialParameter.DENSITY, self.rho_fluid)
        # The bulk modulus is registered only when the model gives it in
        # place of the velocity.
        if self.K is not None:
            add(FluidMaterialParameter.BULK_MODULUS, self.K)
        # Also validates the combination of fluid parameters the model gives.
        add(FluidMaterialParameter.P_WAVE_VELOCITY, velocity_fluid(self))
        add(ElasticMaterialParameter.DENSITY, self.rho)
        add(ElasticMaterialParameter.LAMBDA, self.lmbda)
        add(ElasticMaterialParameter.MU, self.mu)
        add(ElasticMaterialParameter.P_WAVE_VELOCITY, self.c_p)
        add(ElasticMaterialParameter.S_WAVE_VELOCITY, self.c_s)

        self.epsilon = synthetic_data.get("epsilon", None)
        self.delta = synthetic_data.get("delta", None)
        self.gamma = synthetic_data.get("gamma", None)
        self.anisotropy_type = synthetic_data.get("anisotropy_type", None)
        self.theta = synthetic_data.get("theta", None)
        self.phi = synthetic_data.get("phi", None)

        def constant_or_none(name: str) -> fire.Constant | None:
            """Read an optional scalar of ``synthetic_data`` as a Constant.

            Parameters
            ----------
            name : str
                Key in ``synthetic_data``.

            Returns
            -------
            firedrake.Constant or None
                The value as a Constant, or None when it is not given.
            """
            value = synthetic_data.get(name)
            return fire.Constant(value) if value is not None else None

        # Reciprocal quality factors of the GSLS viscoelastic solid.
        self.Q_vp = constant_or_none("Q_vp")
        self.Q_vs = constant_or_none("Q_vs")
        self.Q_epsilon = constant_or_none("Q_epsilon")
        self.Q_delta = constant_or_none("Q_delta")
        self.Q_gamma = constant_or_none("Q_gamma")

    @override
    def matrix_building(self):
        self.current_time = 0.0
        self.X_nm1 = fire.Function(self.function_space)
        self.X_n = fire.Function(self.function_space)
        self.X_np1 = fire.Function(self.function_space)

        # The solid tensors read the solid P velocity from self.c, which
        # otherwise holds the fluid velocity: keep it and restore it.
        c_fluid = self.c
        self.c = self.c_p
        dim = self.dimension
        if self.epsilon is not None and self.delta is not None:
            self.wave_type = WaveType.ANISOTROPIC_VTI_ELASTIC
            self.Elastic_C = C_vti_tensor(self, dim)
            if self.theta is not None:
                self.wave_type = WaveType.ANISOTROPIC_TTI_ELASTIC
                self.Elastic_C = C_tti_tensor(self, self.Elastic_C, dim)
        elif self.viscoelastic:
            # The memory stress is written in Voigt form, so an isotropic
            # viscoelastic solid needs its stiffness tensor too.
            self.Elastic_C = C_isotropic_tensor(self, dim)
        else:
            self.Elastic_C = None
        if self.viscoelastic:
            if self.wave_type == WaveType.ANISOTROPIC_TTI_ELASTIC:
                self.Gamma = Gamma_TTI(self, dim, self.Elastic_C)
            elif self.wave_type == WaveType.ANISOTROPIC_VTI_ELASTIC:
                self.Gamma = Gamma_VTI(self, self.Elastic_C, dim)
            else:
                self.Gamma = Gamma_isotropic(self, dim)
            self._build_memory_variables()
        self.c = c_fluid

        with offloading(self.compute_device):
            construct_acoustic_elastic(self)

        self.fluid_acceleration = fire.Function(
            fire.VectorFunctionSpace(self.submesh_fluid, "CG", self.degree),
            name="FluidAcceleration",
        )
        n_recv = len(self.receiver_locations) if self.receiver_locations else 0
        if n_recv:
            self._fluid_receiver_evaluator = fire.PointEvaluator(
                self.submesh_fluid, self.receiver_locations
            )
        self._vf_normal = [0.0] * n_recv
        self._uf_normal = [0.0] * n_recv

    def _build_memory_variables(self) -> None:
        """Create the GSLS memory variables of the solid.

        They live on the solid submesh and are updated by the time loop of
        `spyro.solvers.time_integration_central_difference` exactly as for
        the pure viscoelastic solids: after each step the strain of the
        solid displacement held in ``X_nm1`` drives
        ``zeta_l <- (1 - dt omega_l) zeta_l + dt omega_l eps``.

        Raises
        ------
        ValueError
            If the numbers of GSLS weights, relaxation frequencies and
            branches differ.
        """
        d = self.input_dictionary["viscoelasticity"]
        self.y_list = [float(y) for y in d["y_gsls"]]
        self.omega_list = [float(w) for w in d["omega_gsls"]]
        num_branches = d["branches"]
        if not len(self.y_list) == len(self.omega_list) == num_branches:
            raise ValueError(
                "viscoelasticity needs one 'y_gsls' and one 'omega_gsls' "
                f"value per branch, got {len(self.y_list)} and "
                f"{len(self.omega_list)} for {num_branches} branches."
            )
        self.strain_space = create_strain_space(self, mesh=self.submesh_solid)
        self.zeta_list = [
            fire.Function(self.strain_space, name=f"Memory variable zeta_{i}")
            for i in range(num_branches)
        ]
        self.eps_n = fire.Function(self.strain_space, name="eps_n")
        self.eps_interp = fire.interpolate(
            fire.sym(fire.grad(self.X_nm1.sub(1))), self.strain_space
        )
        dt = float(self.dt)
        self.zeta_a = [1.0 - dt * w for w in self.omega_list]
        self.zeta_b = [dt * w for w in self.omega_list]

    # ------------------------------------------------------------------
    # States and interface
    # ------------------------------------------------------------------
    @override
    def _get_vstate(self):
        return self.X_n

    @override
    def _set_vstate(self, vstate):
        _assign_by_subfunction(self.X_n, vstate)

    @override
    def _get_prev_vstate(self):
        return self.X_nm1

    @override
    def _set_prev_vstate(self, vstate):
        _assign_by_subfunction(self.X_nm1, vstate)

    @override
    def _get_next_vstate(self):
        return self.X_np1

    @override
    def _set_next_vstate(self, vstate):
        _assign_by_subfunction(self.X_np1, vstate)

    @override
    def get_function(self):
        return self.X_n.sub(0)

    @override
    def get_function_name(self):
        return "AcousticElastic"

    @override
    def rhs_no_pml(self):
        return self.rhs

    @override
    def rhs_no_pml_source(self):
        return self.source_function

    @override
    def update_source_expression(self, t):
        pass

    @override
    def get_control_parameters(self):
        raise NotImplementedError

    @override
    def set_control_parameters(self, controls):
        raise NotImplementedError

    @override
    def gradient_solve(
        self,
        misfit: object = None,
        forward_solution: fire.Function | None = None,
        adjoint_type: AdjointType = AdjointType.AUTOMATED_ADJOINT,
        riesz_map: RieszMapType = RieszMapType.L2,
    ) -> PhysicalParameters:
        """Compute automated-adjoint derivatives of the material parameters.

        The controls are the physical parameters selected through
        :meth:`enable_automated_adjoint`, fields on the fluid or the solid
        submesh. ``misfit`` and ``forward_solution`` belong to the
        hand-implemented adjoint, which does not exist for the coupled
        problem; they are kept so the signature matches the other solvers.

        Parameters
        ----------
        misfit : array_like, optional
            Unused by the automated adjoint.
        forward_solution : firedrake.Function, optional
            Unused by the automated adjoint.
        adjoint_type : AdjointType, optional
            Must be :attr:`AdjointType.AUTOMATED_ADJOINT`.
        riesz_map : RieszMapType, optional
            ``L2`` returns primal gradients and ``l2`` raw derivatives.

        Returns
        -------
        PhysicalParameters
            Derivatives keyed by the selected physical parameters.

        Raises
        ------
        NotImplementedError
            If a hand-implemented adjoint is requested.
        """
        if adjoint_type is not AdjointType.AUTOMATED_ADJOINT:
            raise NotImplementedError(
                "The coupled acoustic-elastic solver only supports the "
                "automated adjoint.",
            )
        return self._automated_adjoint_derivatives(riesz_map)

    @override
    def get_control_parameter_function_space(self):
        raise NotImplementedError

    def _setup_snapshots(self, dictionary):
        vis = dictionary.get("visualization", {})
        self._snapshot_every = vis.get("snapshot_frequency", None)
        self._snapshot_dir = vis.get("snapshot_output_dir", "results/snapshots")
        self._snapshot_step = 0

    # ------------------------------------------------------------------
    # Time step and receivers
    # ------------------------------------------------------------------
    def solve(self):
        if self.solid_receivers is not None:
            self.solid_receiver_history.append(self._sample_solid_receivers())

        if self.record_fluid_displacement and self.receiver_locations:
            self._record_fluid_displacement_from_pressure()

        if not self.point_source_in_form:
            # Otherwise the source is a term of the fluid form, and copying
            # the unused cofunction would only add blocks to the adjoint tape.
            self.source_function_fluid.assign(self.source_function.sub(0))
        self.solid_solver.solve()
        self.fluid_solver.solve()

    @override
    def receiver_field(self) -> fire.Function:
        """Return the pressure, the field the fluid receivers sample.

        The fluid subfunction is used rather than ``split(self.X_n)[0]``:
        the latter is defined on the mixed fluid-solid mesh, and Firedrake
        cannot interpolate it onto a vertex-only mesh of the fluid submesh.
        The adjoint tape re-reads a subfunction from its parent every time
        it is used, so it follows the state as it is updated in time.

        Returns
        -------
        firedrake.Function
            Fluid component of the coupled state.
        """
        return self.X_n.sub(0)

    @override
    def get_forward_solution_receivers(self):
        return _sample_receivers(self.receivers, self.X_n.sub(0), -99999.0)

    def _sample_solid_receivers(self):
        return _sample_receivers(
            self.solid_receivers, self.X_n.sub(1), np.full(self.dimension, -99999.0)
        )

    def _record_fluid_displacement_from_pressure(self) -> None:
        """Record the normal fluid displacement at the fluid receivers.

        The fluid acceleration is ``-grad(p) / rho_f``. Its normal (``z``)
        component at the receivers is integrated twice in time, so the
        displacement is directly comparable with the solid's.

        Returns
        -------
        None
            The displacement of this step is appended to
            ``fluid_displacement_history``.

        Notes
        -----
        The values are read into NumPy with a point evaluator, which is a
        diagnostic only: it is kept off the adjoint tape, where point
        evaluation is not allowed.
        """
        with stop_annotating():
            self.fluid_acceleration.interpolate(
                -fire.grad(self.X_np1.sub(0)) / self.rho_fluid
            )
            acceleration = self._fluid_receiver_evaluator.evaluate(
                self.fluid_acceleration
            )
        dt = self.dt
        for i, af_z in enumerate(acceleration[:, 0]):
            self._vf_normal[i] += dt * af_z
            self._uf_normal[i] += dt * self._vf_normal[i]
        self.fluid_displacement_history.append(list(self._uf_normal))

    # ------------------------------------------------------------------
    # Derived fields
    # ------------------------------------------------------------------
    def _compute_p_equivalent(self):
        dim = self.dimension
        if self.Elastic_C is not None:
            stress = fire.dot(self.Elastic_C, voigt_strain(self.X_n.sub(1), dim))
            self.p_equivalent_function.interpolate(
                -sum(stress[i] for i in range(dim)) / dim
            )
            return self.p_equivalent_function
        if dim == 2:
            K = self.lmbda + self.mu
        elif dim == 3:
            K = self.lmbda + (2.0 / 3.0) * self.mu
        else:
            raise ValueError(f"Unsupported dimension: {dim}")

        u = self.X_n.sub(1)
        self.p_equivalent_function.interpolate(-K * fire.div(u))
        return self.p_equivalent_function

    def _compute_sigma_zz(self):
        u = self.X_n.sub(1)
        if self.Elastic_C is not None:
            stress = fire.dot(self.Elastic_C, voigt_strain(u, self.dimension))
            self.sigma_zz_function.interpolate(stress[0])
            return self.sigma_zz_function
        strain = fire.sym(fire.grad(u))
        sigma_zz_expr = self.lmbda * fire.div(u) + 2.0 * self.mu * strain[0, 0]
        self.sigma_zz_function.interpolate(sigma_zz_expr)
        return self.sigma_zz_function
