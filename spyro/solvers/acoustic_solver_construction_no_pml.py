"""Constructs Firedrake solver for the acoustic wave.

Handles typical BCs, NRBCs or HABCs.
"""

import firedrake as fire
from firedrake import ds, dx, dot, grad, sqrt
from ..utils.typing import AbsorbingBCsType
from ..utils.error_management import (
    mutually_exclusive_parameter_error,
    required_together_parameter_error,
)


def velocity_fluid(wave):
    """Resolve the acoustic wave velocity.

    Uses either an explicit value or the fluid bulk modulus and density. The
    density may also accompany an explicit velocity, as the coupled
    fluid-solid wave needs it for the interface condition.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solver.acoustic_wave.AcousticWave`

    Returns
    -------
    c : UFL expression
        The resolved wave velocity.

    Raises
    ------
    ValueError
        If `wave.c` is given together with `wave.K` (ambiguous), or if `wave.c`
        is not given and only one of `wave.K`/`wave.rho_fluid` is.
    """
    c = wave.c
    K = wave.K
    rho_fluid = wave.rho_fluid

    mutually_exclusive_parameter_error(["velocity_fluid", "bulk_modulus"], [c, K])

    if c is None:
        required_together_parameter_error(
            ["bulk_modulus", "density_fluid"], [K, rho_fluid]
        )
        c = sqrt(K / rho_fluid)

    return c


def build_acoustic_form(
    wave,
    u_trial,
    v_test,
    u_n,
    u_nm1,
    quad_rule,
    stiffness_quad_rule: dict | None = None,
    lumped_surface_quad_rule: dict | None = None,
):
    """Build the weak form of the acoustic wave equation for one time step.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    u_trial : `firedrake.TrialFunction`
        Trial function for the pressure field at the next time step.
    v_test : `firedrake.TestFunction`
        Test function for the pressure field.
    u_n : `firedrake.Function`
        Pressure field at the current time step.
    u_nm1 : `firedrake.Function`
        Pressure field at the previous time step.
    quad_rule : dict
        Quadrature rule for the volume integrals other than the stiffness term.
    stiffness_quad_rule : dict, optional
        Quadrature rule of the stiffness term. Default is
        ``wave.stiffness_quadrature_rule``.
    lumped_surface_quad_rule : dict, optional
        Boundary quadrature rule of the non-reflecting boundary term, which is
        in the unknown. Default is ``wave.lumped_surface_quadrature_rule``.

    Returns
    -------
    form : UFL form
        The combined weak form (mass + stiffness + source + absorbing terms).

    Raises
    ------
    ValueError
        If `c` is given together with `K` or `rho_fluid` (ambiguous), or if
        only one of `K`/`rho_fluid` is given (incomplete).

    Notes
    -----
    The stiffness term uses ``wave.stiffness_quadrature_rule``, which differs from
    ``quad_rule`` on KMV triangles and tetrahedra of degrees 2 to 4 (see
    :func:`spyro.domains.quadrature.kmv_stiffness_rule`). The time derivative of
    the non-reflecting boundary condition is a central difference, integrated with
    ``wave.lumped_surface_quadrature_rule`` so the operator stays diagonal.
    """
    c = velocity_fluid(wave)
    dt = wave.dt

    m1 = (
        (1 / (c * c))
        * ((u_trial - 2.0 * u_n + u_nm1) / dt**2)
        * v_test
        * dx(**quad_rule)
    )
    if stiffness_quad_rule is None:
        stiffness_quad_rule = wave.stiffness_quadrature_rule
    a = dot(grad(u_n), grad(v_test)) * dx(**stiffness_quad_rule)

    le = 0.0
    q = wave.source_expression
    if q is not None:
        le += -q * v_test * dx(**quad_rule)
    if wave.point_source_in_form:
        # See Sources.source_term. The time function is zero until a forward
        # solve sets it, and the implemented adjoint switches it off again.
        le += -wave.sources.source_term(v_test, dx(**quad_rule))

    if wave.abc_active and not wave.abc_get_ref_model:
        if wave.abc_type == AbsorbingBCsType.HYBRID:
            weak_expr_abc = dot((u_n - u_nm1) / dt, v_test)
            f_abc = (1 / c) * weak_expr_abc
            qr_s = wave.surface_quadrature_rule

            # NRBC
            le += wave.cosHig * f_abc * ds(**qr_s)

            # Damping
            le += (
                wave.eta_mask
                * weak_expr_abc
                * (1 / (c * c))
                * wave.eta_habc
                * dx(**quad_rule)
            )

        else:
            # The central difference of the time derivative keeps the stability
            # limit of the scheme without the boundary term, which the backward
            # difference about halves. The lumped boundary rule keeps the operator
            # diagonal, as the boundary term is in the unknown u_trial.
            f_abc = (1 / c) * dot((u_trial - u_nm1) / (2 * dt), v_test)
            qr_s = lumped_surface_quad_rule
            if qr_s is None:
                qr_s = wave.lumped_surface_quadrature_rule
            if wave.absorb_top:
                le += f_abc * ds(1, **qr_s)
            if wave.absorb_bottom:
                le += f_abc * ds(2, **qr_s)
            if wave.absorb_right:
                le += f_abc * ds(3, **qr_s)
            if wave.absorb_left:
                le += f_abc * ds(4, **qr_s)
            if wave.dimension == 3:
                if wave.absorb_front:
                    le += f_abc * ds(5, **qr_s)
                if wave.absorb_back:
                    le += f_abc * ds(6, **qr_s)

    # form = m1 + a - le
    # Signal for le is + in derivation, see Salas et al (2022)
    # doi: https://doi.org/10.1016/j.apm.2022.09.014
    # TODO: Add citation
    return m1 + a + le


def construct_solver_or_matrix_no_pml(wave):
    """Build the Firedrake solver for the acoustic wave, without PML.

    Handles typical BCs, NRBCs or HABCs.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    """
    V = wave.function_space
    quad_rule = wave.quadrature_rule

    # typical CG FEM in 2d/3d
    u = fire.TrialFunction(V)
    v = fire.TestFunction(V)

    u_nm1 = fire.Function(V, name="pressure t-dt")
    u_n = fire.Function(V, name="pressure")
    u_np1 = fire.Function(V, name="pressure t+dt")
    wave.u_nm1 = u_nm1
    wave.u_n = u_n
    wave.u_np1 = u_np1

    wave.current_time = 0.0

    form = build_acoustic_form(wave, u, v, u_n, u_nm1, quad_rule)

    wave.rhs = fire.rhs(form)
    wave.lhs = fire.lhs(form)
    wave.source_function = fire.Cofunction(V.dual())

    lin_var = fire.LinearVariationalProblem(
        wave.lhs,
        wave.rhs + wave.source_function,
        u_np1,
        constant_jacobian=True,
        form_compiler_parameters=wave.form_compiler_parameters,
    )
    solver_parameters = dict(wave.solver_parameters)
    solver_parameters["mat_type"] = "matfree"
    wave.solver = fire.LinearVariationalSolver(
        lin_var,
        solver_parameters=solver_parameters,
    )
