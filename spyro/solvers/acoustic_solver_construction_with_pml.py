"""Constructs Firedrake solver for the acosutic wave with a PML."""

from math import isclose, pi
from typing import TYPE_CHECKING

from firedrake import (
    Cofunction,
    DirichletBC,
    dot,
    Function,
    grad,
    inner,
    LinearVariationalProblem,
    LinearVariationalSolver,
    split,
    TestFunctions,
    TrialFunctions,
)
import firedrake as fire
from pyadjoint import stop_annotating
from ..domains.space import create_function_space
from ..meshing.mesh_tags import DOMAIN_CELL_TAG, PML_CELL_TAG
from ..utils.typing import AbsorbingBCsType, BoundaryConditionsType, PMLType

if TYPE_CHECKING:
    from ufl.core.expr import Expr

    from .acoustic_wave import AcousticWave


# Work from Keith Roberts, Eduardo Moscatelli,
# Ruben Andres Salas and Alexandre Olender
# Formulation based on:
#   "Efficient PML for the wave equation". Grote and Sim (2010)
#   "A Modified PML Acoustic Wave Equation". Kim (2019)
# TODO: Add citations


def uses_split_quadrature(wave: "AcousticWave") -> bool:
    """Return whether the PML cells integrate the stiffness with the mass rule.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.

    Returns
    -------
    bool
        `True` for a 3D PML problem, other than the reference model, whose
        stiffness rule differs from its mass rule (KMV tetrahedra).

    Notes
    -----
    On KMV tetrahedra of degree 3, integrating the stiffness with its own rule and
    the PML terms with the mass rule in the same cells gives a mode that grows by
    about ``exp(40 t)``, whatever the time step. With the mass rule for every term
    of the PML cells there is no such mode. The physical domain keeps the stiffness
    rule.
    """
    return (
        wave.dimension == 3
        and wave.abc_active
        and wave.abc_type == AbsorbingBCsType.PML
        and not wave.abc_get_ref_model
        and wave.stiffness_quadrature_rule != wave.quadrature_rule
    )


def stiffness_form(wave: "AcousticWave", integrand: "Expr") -> fire.Form:
    """Integrate the stiffness integrand with the rules of the PML solver.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    integrand : `ufl.core.expr.Expr`
        Stiffness integrand, such as ``dot(grad(u), grad(v))``.

    Returns
    -------
    `ufl.Form`
        The integrand on ``wave.stiffness_quadrature_rule``, or, if
        :func:`uses_split_quadrature`, on that rule in the cells tagged
        ``DOMAIN_CELL_TAG`` and on ``wave.quadrature_rule`` in the cells tagged
        ``PML_CELL_TAG``.

    Raises
    ------
    ValueError
        If :func:`uses_split_quadrature` and the cells of ``wave.mesh`` are not all
        tagged ``PML_CELL_TAG`` or ``DOMAIN_CELL_TAG``.
    """
    k_rule = wave.stiffness_quadrature_rule
    dx_k = fire.dx(**k_rule) if k_rule else fire.dx
    if not uses_split_quadrature(wave):
        return integrand * dx_k
    _check_pml_cell_tags(wave.mesh)
    quad_rule = wave.quadrature_rule
    dx = fire.dx(**quad_rule) if quad_rule else fire.dx
    return integrand * dx_k(DOMAIN_CELL_TAG) + integrand * dx(PML_CELL_TAG)


def _check_pml_cell_tags(mesh: fire.MeshGeometry) -> None:
    """Check that every cell of the mesh is tagged as PML or physical domain.

    Parameters
    ----------
    mesh : `firedrake.MeshGeometry`
        Mesh of the physical domain and its absorbing layer.

    Raises
    ------
    ValueError
        If no cell is tagged ``PML_CELL_TAG`` or some cell is tagged neither
        ``PML_CELL_TAG`` nor ``DOMAIN_CELL_TAG``.

    Notes
    -----
    ``dx(tag)`` integrates to zero on a mesh without that tag, so on an untagged
    mesh the split stiffness would vanish silently. The volumes are not recorded on
    the adjoint tape.
    """
    one = fire.Constant(1.0)
    with stop_annotating():
        volume = fire.assemble(one * fire.dx(domain=mesh))
        pml_volume = fire.assemble(one * fire.dx(PML_CELL_TAG, domain=mesh))
        tagged_volume = fire.assemble(
            one * fire.dx((PML_CELL_TAG, DOMAIN_CELL_TAG), domain=mesh)
        )
    if pml_volume <= 0.0 or not isclose(tagged_volume, volume, rel_tol=1e-10):
        raise ValueError(
            f"A 3D PML with KMV elements needs a mesh whose cells are tagged "
            f"{PML_CELL_TAG} (PML) or {DOMAIN_CELL_TAG} (physical domain), such as "
            "the meshes of mesh_type 'spyro_mesh'."
        )


def forms_pml(wave, W, X_n, X_nm1):
    """Build the variational form for the wave equation with a PML.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    W : `Firedrake.MixedFunctionSpace`
        Mixed function space for the wave equation with PML
    X_n : `Firedrake.Function`
        State variable at time step n
    X_nm1 : `Firedrake.Function`
        State variable at time step n - 1

    Returns
    -------
    FF : `Firedrake.Form`
        Variational form for the wave equation with PML
    fix_bnd : `Firedrake.DirichletBC`
        Dirichlet boundary conditions applied to the PML boundaries

    Raises
    ------
    ValueError
        If the formulation is ``PMLType.FREQUENCY_SHIFTED``, ``wave.abc_pml_alpha`` is
        `None` and the source frequency is not set.
    ValueError
        If :func:`uses_split_quadrature` and the mesh cells are not tagged as PML or
        physical domain; see :func:`stiffness_form`.

    Notes
    -----
    ``wave.abc_pml_type`` selects the formulation (dictionary key ``pml_type``; see
    :class:`~spyro.utils.typing.PMLType`). With ``PMLType.FREQUENCY_SHIFTED`` the
    damping ``Gamma_1`` of the auxiliary equation is shifted by ``alpha * I``, with
    ``alpha`` from ``wave.abc_pml_alpha`` or, if that is `None`, ``pi`` times the
    source frequency.

    If :func:`uses_split_quadrature`, the PML cells integrate the stiffness and the
    coupling term ``inner(pp, grad(v))`` with the mass rule; see
    :func:`stiffness_form`.

    In the UFL forms, however, reference ``X_n``/``X_nm1`` directly via ``fire.split``.
    The pyadjoint tape tracks ``X_n.assign(X_np1)`` between time steps; the subfunction
    Functions are separately-tracked tape variables that are never explicitly written to
    in the tape, so on replay their tape values stay at the initial (zero) state, making
    ``J`` constant w.r.t. the control. Using ``fire.split(X_n)`` keeps the form dependent
    on ``X_n`` itself, which is updated correctly on replay.
    This is what makes the PML Taylor test converge.
    """

    # Simulation parameters for PML formulation
    wave.layer_ops.pml_layer(wave)
    dt = wave.dt
    c = wave.c
    c_sqr_inv = 1. / (c * c)
    quad_rule = wave.quadrature_rule
    dx = fire.dx(**quad_rule) if quad_rule else fire.dx

    # Trial and test functions, and state variables
    if wave.dimension == 2:
        u, pp = TrialFunctions(W)
        v, qq = TestFunctions(W)
        u_n, pp_n = split(X_n)
        u_nm1, _ = split(X_nm1)

    elif wave.dimension == 3:
        u, psi, pp = TrialFunctions(W)
        v, phi, qq = TestFunctions(W)
        u_n, psi_n, pp_n = split(X_n)
        u_nm1, psi_nm1, _ = split(X_nm1)

    # Acoustic form
    m1 = c_sqr_inv * ((u - 2. * u_n + u_nm1) / dt**2) * v
    a = dot(grad(u_n), grad(v))
    # The stiffness rule of the solver without PML and of AcousticWave.modal_weak_forms
    k_rule = wave.stiffness_quadrature_rule
    dx_k = fire.dx(**k_rule) if k_rule else fire.dx
    FF = m1 * dx + stiffness_form(wave, a)

    # Point source, on the pressure only; see Sources.source_term.
    if wave.point_source_in_form:
        FF -= wave.sources.source_term(v, dx)

    # Surfaces to apply boundary conditions (NRBCs or Traditional BCs)
    bc_surf = tuple([non_free_surf for non_free_surf, status in
                     wave.mesh_parameters.boundary_ids_map.items() if status])
    bc_bndr = wave.layer_ops.bc_boundary_pml

    if not wave.abc_get_ref_model:

        # Common PML forms (Backward difference for first time derivative).
        # Coupling of the auxiliary field to the pressure, integrated by parts.
        pml3 = inner(pp_n, grad(v))
        # -------------------------------------------------------
        mm1 = dot((pp - pp_n) / dt, qq)  # 1st order in error

        # Damping profiles and matrices
        sigma_x, sigma_z = wave.layer_ops.sigma_x, wave.layer_ops.sigma_z
        if wave.dimension == 2:
            Gamma_1, Gamma_2 = wave.layer_ops.damping_pml_2d()

        elif wave.dimension == 3:
            sigma_y = wave.layer_ops.sigma_y
            Gamma_1, Gamma_2, Gamma_3 = wave.layer_ops.damping_pml_3d()

        # PML forms (Backward difference for first time derivative)
        mm2 = inner(dot(Gamma_1, pp_n), qq)
        if wave.abc_pml_type == PMLType.FREQUENCY_SHIFTED:
            alpha = wave.abc_pml_alpha
            if alpha is None:
                if wave.frequency is None:
                    raise ValueError(
                        "pml_type 'frequency_shifted' needs 'pml_alpha' or a source "
                        "frequency."
                    )
                alpha = pi * wave.frequency
            mm2 += alpha * inner(pp_n, qq)
        dd1 = inner(dot(Gamma_2, grad(u_n)), qq)
        # -------------------------------------------------------
        if wave.dimension == 2:
            pml1 = (sigma_z + sigma_x) * ((u_n - u_nm1) / dt) * v
            pml2 = sigma_z * sigma_x * u_n * v

        elif wave.dimension == 3:
            pml1 = (sigma_z + sigma_x + sigma_y) * ((u_n - u_nm1) / dt) * v
            pml2 = (sigma_z * sigma_x + sigma_x * sigma_y + sigma_z * sigma_y) * u_n * v
            pml4 = (sigma_z * sigma_x * sigma_y) * psi_n * v
            FF += c_sqr_inv * pml4 * dx
            # -------------------------------------------------------
            dd2 = -inner(dot(Gamma_3, grad(psi_n)), qq)
            FF += dd2 * dx
            # -------------------------------------------------------
            mmm1 = ((psi - psi_n) / dt) * phi
            uuu1 = -u_n * phi
            FF += (mmm1 + uuu1) * dx

        dx_pml3 = dx if uses_split_quadrature(wave) else dx_k
        FF += c_sqr_inv * (pml1 + pml2) * dx + pml3 * dx_pml3
        # -------------------------------------------------------
        FF += (mm1 + mm2 + dd1) * dx

        # Apply NRBCs (Higdon or Sommerfeld) at PML boundaries
        if bc_bndr in [BoundaryConditionsType.HIGDON, BoundaryConditionsType.SOMMERFELD]:
            ds = fire.ds(bc_surf, **quad_rule) if quad_rule else fire.ds(bc_surf)
            f_abc = c * ((u_n - u_nm1) / dt) * v
            le = wave.layer_ops.cosHig * f_abc * ds
            FF += le

    # Dirichlet BCs for PML model or Neumann BCs for the reference model
    get_ref_model_negat = not wave.abc_get_ref_model
    fix_bnd = DirichletBC(W.sub(0), 0., bc_surf) if \
        bc_bndr == BoundaryConditionsType.DIRICHLET and get_ref_model_negat else None

    return FF, fix_bnd


def construct_solver_or_matrix_with_pml(wave):
    """Build solver operators for wave propagator with a PML.

    Doesn't create mass matrices if matrix_free option is on, which it is by default.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.

    Returns
    -------
    None

    Notes
    -----
    Keep Function-typed subfunction views for non-form usage (in-place ``.assign``,
    ``.dat`` access for receiver output, etc.). They share storage with ``X_n``/``X_nm1``
    so writes to the mixed Functions are visible through these views.
    """

    # Build mixed function space
    V = wave.function_space
    Z = create_function_space(wave.mesh, V.ufl_element(),
                              dim=wave.dimension)
    wave.vector_function_space = Z
    if wave.dimension == 2:
        W = V * Z
    elif wave.dimension == 3:
        W = V * V * Z
    wave.mixed_function_space = W

    # State variables
    X_np1 = Function(W)
    X_n = Function(W)
    X_nm1 = Function(W)

    if wave.dimension == 2:
        u_n_func, pp_n_func = X_n.subfunctions
        u_nm1_func, _ = X_nm1.subfunctions

    elif wave.dimension == 3:
        u_n_func, psi_n_func, pp_n_func = X_n.subfunctions
        u_nm1_func, psi_nm1_func, _ = X_nm1.subfunctions

    wave.u_n = u_n_func
    wave.X_np1 = X_np1
    wave.X_n = X_n
    wave.X_nm1 = X_nm1

    # Build variational forms
    FF, fix_bnd = forms_pml(wave, W, X_n, X_nm1)
    wave.lhs = fire.lhs(FF)
    wave.rhs = fire.rhs(FF)
    wave.source_function = Cofunction(W.dual())
    wave.B = Cofunction(W.dual())

    # Build solver
    lin_var = LinearVariationalProblem(
        wave.lhs, wave.rhs + wave.source_function,
        X_np1, bcs=fix_bnd, constant_jacobian=True,
    )
    solver_parameters = dict(wave.solver_parameters)
    solver_parameters["mat_type"] = "matfree"
    wave.solver = LinearVariationalSolver(lin_var, solver_parameters=solver_parameters)
