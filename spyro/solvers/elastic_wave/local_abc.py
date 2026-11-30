from firedrake import (Constant, ds, TestFunction, TrialFunction)
from spyro.utils.typing import WaveType

#: Boundary markers in spyro's convention (:func:`spyro.meshing.rectangle_mesh`
#: and :mod:`spyro.adaptivity.mesh_generation`): the top ``z = 0`` is 1, the
#: bottom 2, ``x_min`` 3, ``x_max`` 4, ``y_min`` 5 and ``y_max`` 6.
TOP, BOTTOM, X_MIN, X_MAX, Y_MIN, Y_MAX = 1, 2, 3, 4, 5, 6


def absorbing_boundaries(abc_dict: dict) -> dict[int, bool]:
    """Which boundaries carry the local absorbing condition.

    Read from the ``absorb_*`` flags of the absorbing-boundary dictionary,
    with the marker of each flag as in the acoustic solver. A flag left out
    absorbs, so that the default stays the historical one of the elastic
    solver (every boundary absorbing); a free surface is obtained with
    ``"absorb_top": False``, which leaves the natural, traction-free
    condition on the top.

    Parameters
    ----------
    abc_dict : dict
        The ``absorving_boundary_conditions`` dictionary.

    Returns
    -------
    dict
        ``{marker: absorbs}`` for the six markers.
    """
    return {TOP: abc_dict.get("absorb_top", True),
            BOTTOM: abc_dict.get("absorb_bottom", True),
            X_MIN: abc_dict.get("absorb_right", True),
            X_MAX: abc_dict.get("absorb_left", True),
            Y_MIN: abc_dict.get("absorb_front", True),
            Y_MAX: abc_dict.get("absorb_back", True)}


def local_abc_form(wave):
    '''
    Returns the linear form associated with the traction loads
    when combined with local absorbing boundary conditions.
    '''
    abc_dict = wave.input_dictionary.get("absorving_boundary_conditions", None)
    if abc_dict is None:
        return 0
    else:
        abc_active = abc_dict.get("status", False)
        if abc_active:
            abc_type = abc_dict.get("nrbc", {}).get("type", "Stacey")
            dt_scheme = abc_dict.get("nrbc", {}).get("dt_scheme", "backward")
        else:
            return 0
    active = absorbing_boundaries(abc_dict)

    if wave.wave_type not in (WaveType.ISOTROPIC_ACOUSTIC, WaveType.ISOTROPIC_ELASTIC):
        raise NotImplementedError(
            f"local_abc_form does not support wave type {wave.wave_type}."
        )

    V = wave.function_space
    v = TestFunction(V)
    u_nm1 = wave.u_nm1
    u_n = wave.u_n

    dt = Constant(wave.dt)
    rho = wave.rho
    c_p = wave.c
    c_s = wave.c_s

    qr_s = wave.surface_quadrature_rule

    # Index of each coordinate
    iz = 0
    ix = 1
    iy = 2

    # Partial derivatives
    if dt_scheme == "backward":
        uz_dt = (u_n[iz] - u_nm1[iz])/dt
        ux_dt = (u_n[ix] - u_nm1[ix])/dt
    elif dt_scheme == "backward_2nd":
        u_nm2 = wave.u_nm2
        uz_dt = (3*u_n[iz] - 4*u_nm1[iz] + u_nm2[iz])/(2*dt)
        ux_dt = (3*u_n[ix] - 4*u_nm1[ix] + u_nm2[ix])/(2*dt)
    elif dt_scheme == "central":
        u = TrialFunction(V)
        uz_dt = (u[iz] - u_nm1[iz])/(2*dt)
        ux_dt = (u[ix] - u_nm1[ix])/(2*dt)
    else:
        raise NotImplementedError(
            f"Unsupported time discretization: {dt_scheme}")
    uz_dz = u_n[iz].dx(iz)
    uz_dx = u_n[iz].dx(ix)
    ux_dz = u_n[ix].dx(iz)
    ux_dx = u_n[ix].dx(ix)
    if wave.dimension == 3:
        if dt_scheme == "backward":
            uy_dt = (u_n[iy] - u_nm1[iy])/dt
        elif dt_scheme == "backward_2nd":
            uy_dt = (3*u_n[iy] - 4*u_nm1[iy] + u_nm2[iy])/(2*dt)
        elif dt_scheme == "central":
            uy_dt = (u[iy] - u_nm1[iy])/(2*dt)
        uz_dy = u_n[iz].dx(iy)
        ux_dy = u_n[ix].dx(iy)
        uy_dz = u_n[iy].dx(iz)
        uy_dx = u_n[iy].dx(ix)
        uy_dy = u_n[iy].dx(iy)
    else:
        uy_dt = None
        uz_dy = None
        ux_dy = None
        uy_dz = None
        uy_dx = None
        uy_dy = None

    if abc_type == "Stacey":
        callback = stacey_terms
    elif abc_type == "CE_A1":
        callback = clayton_engquist_A1_terms
    else:
        raise NotImplementedError(f"Unsupported local ABC: {abc_type}")

    return callback(wave.dimension, rho, c_p, c_s,
                    v, iz, ix, iy, qr_s, active,
                    uz_dt, ux_dt, uy_dt,
                    uz_dz, ux_dz, uy_dz,
                    uz_dx, ux_dx, uy_dx,
                    uz_dy, ux_dy, uy_dy)


def clayton_engquist_A1_terms(ndim, rho, c_p, c_s,
                              v, iz, ix, iy, qr_s, active,
                              uz_dt, ux_dt, uy_dt,
                              uz_dz, ux_dz, uy_dz,
                              uz_dx, ux_dx, uy_dx,
                              uz_dy, ux_dy, uy_dy):
    """Clayton-Engquist A1 tractions on the absorbing boundaries.

    Each plane uses the one-way relation of the waves leaving through it,
    on the marker of that plane in spyro's convention.

    Parameters
    ----------
    ndim : int
        Spatial dimension.
    rho, c_p, c_s : ufl.core.expr.Expr
        Density and P- and S-wave velocities.
    v : firedrake.Argument
        Vector test function.
    iz, ix, iy : int
        Component index of ``z``, ``x`` and ``y``.
    qr_s : dict
        Surface quadrature rule.
    active : dict
        ``{marker: absorbs}``, from :func:`absorbing_boundaries`.
    uz_dt, ux_dt, uy_dt : ufl.core.expr.Expr
        Time derivatives of the displacement components (``uy_dt`` is
        ``None`` in 2D, as are the other ``y`` terms).
    uz_dz, ux_dz, uy_dz, uz_dx, ux_dx, uy_dx, uz_dy, ux_dy, uy_dy : ufl.core.expr.Expr
        Spatial derivatives of the displacement components.

    Returns
    -------
    ufl.Form or int
        Traction form on the absorbing boundaries (0 when none absorbs).
    """

    F_t = 0

    # Plane z = -(Lz + pad)
    if active[BOTTOM]:
        sig_zz = rho*c_p*uz_dt + rho*(c_p**2 - 2*c_s**2)*ux_dx
        if ndim == 3:
            sig_zz += rho*(c_p**2 - 2*c_s**2)*uy_dy
        sig_xz = rho*c_s*ux_dt + rho*(c_s**2)*uz_dx
        F_t += -(sig_zz*v[iz] + sig_xz*v[ix])*ds(BOTTOM, **qr_s)
        if ndim == 3:
            sig_yz = rho*c_s*uy_dt + rho*(c_s**2)*uz_dy
            F_t += -sig_yz*v[iy]*ds(BOTTOM, **qr_s)

    # Plane z = 0
    if active[TOP]:
        sig_zz = -rho*c_p*uz_dt + rho*(c_p**2 - 2*c_s**2)*ux_dx
        if ndim == 3:
            sig_zz += rho*(c_p**2 - 2*c_s**2)*uy_dy
        sig_xz = -rho*c_s*ux_dt + rho*(c_s**2)*uz_dx
        F_t += (sig_zz*v[iz] + sig_xz*v[ix])*ds(TOP, **qr_s)
        if ndim == 3:
            sig_yz = -rho*c_s*uy_dt + rho*(c_s**2)*uz_dy
            F_t += sig_yz*v[iy]*ds(TOP, **qr_s)

    # Plane x = -pad
    if active[X_MIN]:
        sig_zx = rho*c_s*uz_dt + rho*(c_s**2)*ux_dz
        sig_xx = rho*c_p*ux_dt + rho*(c_p**2 - 2*c_s**2)*uz_dz
        if ndim == 3:
            sig_xx += rho*(c_p**2 - 2*c_s**2)*uy_dy
        F_t += -(sig_zx*v[iz] + sig_xx*v[ix])*ds(X_MIN, **qr_s)
        if ndim == 3:
            sig_yx = rho*c_s*uy_dt + rho*(c_s**2)*ux_dy
            F_t += -sig_yx*v[iy]*ds(X_MIN, **qr_s)

    # Plane x = Lx + pad
    if active[X_MAX]:
        sig_zx = -rho*c_s*uz_dt + rho*(c_s**2)*ux_dz
        sig_xx = -rho*c_p*ux_dt + rho*(c_p**2 - 2*c_s**2)*uz_dz
        if ndim == 3:
            sig_xx += rho*(c_p**2 - 2*c_s**2)*uy_dy
        F_t += (sig_zx*v[iz] + sig_xx*v[ix])*ds(X_MAX, **qr_s)
        if ndim == 3:
            sig_yx = -rho*c_s*uy_dt + rho*(c_s**2)*ux_dy
            F_t += sig_yx*v[iy]*ds(X_MAX, **qr_s)

    if ndim == 3:
        # Plane y = 0
        if active[Y_MIN]:
            sig_zy = rho*c_s*uz_dt + rho*(c_s**2)*uy_dz
            sig_xy = rho*c_s*ux_dt + rho*(c_s**2)*uy_dx
            sig_yy = rho*c_p*uy_dt + rho*(c_p**2 - 2*c_s**2)*(uz_dz + ux_dx)
            F_t += -(sig_zy*v[iz] + sig_xy*v[ix] + sig_yy*v[iy])*ds(Y_MIN, **qr_s)

        # Plane y = L_y + 2*pad
        if active[Y_MAX]:
            sig_zy = -rho*c_s*uz_dt + rho*(c_s**2)*uy_dz
            sig_xy = -rho*c_s*ux_dt + rho*(c_s**2)*uy_dx
            sig_yy = -rho*c_p*uy_dt + rho*(c_p**2 - 2*c_s**2)*(uz_dz + ux_dx)
            F_t += (sig_zy*v[iz] + sig_xy*v[ix] + sig_yy*v[iy])*ds(Y_MAX, **qr_s)

    return F_t


def stacey_terms(ndim, rho, c_p, c_s,
                 v, iz, ix, iy, qr_s, active,
                 uz_dt, ux_dt, uy_dt,
                 uz_dz, ux_dz, uy_dz,
                 uz_dx, ux_dx, uy_dx,
                 uz_dy, ux_dy, uy_dy):
    """Stacey tractions on the absorbing boundaries.

    Each plane uses the one-way relation of the waves leaving through it,
    on the marker of that plane in spyro's convention.

    Parameters
    ----------
    ndim : int
        Spatial dimension.
    rho, c_p, c_s : ufl.core.expr.Expr
        Density and P- and S-wave velocities.
    v : firedrake.Argument
        Vector test function.
    iz, ix, iy : int
        Component index of ``z``, ``x`` and ``y``.
    qr_s : dict
        Surface quadrature rule.
    active : dict
        ``{marker: absorbs}``, from :func:`absorbing_boundaries`.
    uz_dt, ux_dt, uy_dt : ufl.core.expr.Expr
        Time derivatives of the displacement components (``uy_dt`` is
        ``None`` in 2D, as are the other ``y`` terms).
    uz_dz, ux_dz, uy_dz, uz_dx, ux_dx, uy_dx, uz_dy, ux_dy, uy_dy : ufl.core.expr.Expr
        Spatial derivatives of the displacement components.

    Returns
    -------
    ufl.Form or int
        Traction form on the absorbing boundaries (0 when none absorbs).
    """

    F_t = 0

    # Plane z = -(Lz + pad)
    if active[BOTTOM]:
        sig_zz = rho*c_p*uz_dt + rho*c_s*(c_p - 2*c_s)*ux_dx
        if ndim == 3:
            sig_zz += rho*c_s*(c_p - 2*c_s)*uy_dy
        sig_xz = rho*c_s*ux_dt - rho*c_s*(c_p - 2*c_s)*uz_dx
        F_t += -(sig_zz*v[iz] + sig_xz*v[ix])*ds(BOTTOM, **qr_s)
        if ndim == 3:
            sig_yz = rho*c_s*uy_dt - rho*c_s*(c_p - 2*c_s)*uz_dy
            F_t += -sig_yz*v[iy]*ds(BOTTOM, **qr_s)

    # Plane z = 0
    if active[TOP]:
        sig_zz = -rho*c_p*uz_dt + rho*c_s*(c_p - 2*c_s)*ux_dx
        if ndim == 3:
            sig_zz += rho*c_s*(c_p - 2*c_s)*uy_dy
        sig_xz = -rho*c_s*ux_dt - rho*c_s*(c_p - 2*c_s)*uz_dx
        F_t += (sig_zz*v[iz] + sig_xz*v[ix])*ds(TOP, **qr_s)
        if ndim == 3:
            sig_yz = -rho*c_s*uy_dt - rho*c_s*(c_p - 2*c_s)*uz_dy
            F_t += sig_yz*v[iy]*ds(TOP, **qr_s)

    # Plane x = -pad
    if active[X_MIN]:
        sig_zx = rho*c_s*uz_dt - rho*c_s*(c_p - 2*c_s)*ux_dz
        sig_xx = rho*c_p*ux_dt + rho*c_s*(c_p - 2*c_s)*uz_dz
        if ndim == 3:
            sig_xx += rho*c_s*(c_p - 2*c_s)*uy_dy
        F_t += -(sig_zx*v[iz] + sig_xx*v[ix])*ds(X_MIN, **qr_s)
        if ndim == 3:
            sig_yx = rho*c_s*uy_dt - rho*c_s*(c_p - 2*c_s)*ux_dy
            F_t += -sig_yx*v[iy]*ds(X_MIN, **qr_s)

    # Plane x = Lx + pad
    if active[X_MAX]:
        sig_zx = -rho*c_s*uz_dt - rho*c_s*(c_p - 2*c_s)*ux_dz
        sig_xx = -rho*c_p*ux_dt + rho*c_s*(c_p - 2*c_s)*uz_dz
        if ndim == 3:
            sig_xx += rho*c_s*(c_p - 2*c_s)*uy_dy
        F_t += (sig_zx*v[iz] + sig_xx*v[ix])*ds(X_MAX, **qr_s)
        if ndim == 3:
            sig_yx = -rho*c_s*uy_dt - rho*c_s*(c_p - 2*c_s)*ux_dy
            F_t += sig_yx*v[iy]*ds(X_MAX, **qr_s)

    if ndim == 3:
        # Plane y = 0
        if active[Y_MIN]:
            sig_zy = rho*c_s*uz_dt - rho*c_s*(c_p - 2*c_s)*uy_dz
            sig_xy = rho*c_s*ux_dt - rho*c_s*(c_p - 2*c_s)*uy_dx
            sig_yy = rho*c_p*uy_dt + rho*c_s*(c_p - 2*c_s)*(uz_dz + ux_dx)
            F_t += -(sig_zy*v[iz] + sig_xy*v[ix] + sig_yy*v[iy])*ds(Y_MIN, **qr_s)

        # Plane y = L_y + 2*pad
        if active[Y_MAX]:
            sig_zy = -rho*c_s*uz_dt - rho*c_s*(c_p - 2*c_s)*uy_dz
            sig_xy = -rho*c_s*ux_dt - rho*c_s*(c_p - 2*c_s)*uy_dx
            sig_yy = -rho*c_p*uy_dt + rho*c_s*(c_p - 2*c_s)*(uz_dz + ux_dx)
            F_t += (sig_zy*v[iz] + sig_xy*v[ix] + sig_yy*v[iy])*ds(Y_MAX, **qr_s)

    return F_t
