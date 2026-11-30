"""Quadratic damping layer along the bottom and the sides of the mesh.

Shared by the acoustic and the elastic solvers without PML: the acoustic
equation adds :math:`(\\gamma/c^2)\\,\\partial_t u` and the elastic one
:math:`\\rho\\gamma\\,\\partial_t \\mathbf{u}`, both discretized as
:math:`(u^n - u^{n-1})/\\Delta t`.
"""

import numpy as np
import firedrake as fire

from ..domains.space import create_function_space


def damping_profile(wave) -> fire.Function:
    """Quadratic damping coefficient of the layer along the bottom and sides.

    The layer is the outer ``pad_length`` of the mesh on the bottom and on
    both sides, found from the extent of the mesh; the top is not damped.
    With :math:`d` the distance into the layer and :math:`L` its thickness,

    .. math::

        \\gamma = \\gamma_{\\max} \\left(\\frac{d}{L}\\right)^2, \\qquad
        \\gamma_{\\max} = \\frac{3 v_{\\max} \\ln(1/R)}{2L},

    with :math:`R` the theoretical reflection of the layer and
    :math:`v_{\\max}` the ``reference_velocity`` of the layer, or, without
    one, the largest velocity of the model. A reference keeps the layer the
    same for every model, so that an inversion, which differentiates the
    forms but not this maximum, has the exact derivative.

    Parameters
    ----------
    wave : `spyro.solvers.wave.Wave`
        Acoustic or elastic wave with its mesh, P-wave velocity ``c`` and
        ``damping_layer`` set.

    Returns
    -------
    firedrake.Function
        :math:`\\gamma` (1/s) in the scalar space of the wave's element,
        zero inside.
    """
    mesh = wave.mesh
    V = create_function_space(mesh, wave.method, wave.degree)
    comm = mesh.comm
    pad = wave.damping_layer["pad_length"]
    reflection = wave.damping_layer["reflection"]
    coordinates = mesh.coordinates.dat.data_ro
    z_min = comm.allreduce(float(coordinates[:, 0].min()), op=_min_op())
    x_min = comm.allreduce(float(coordinates[:, 1].min()), op=_min_op())
    x_max = comm.allreduce(float(coordinates[:, 1].max()), op=_max_op())
    v_max = wave.damping_layer.get("reference_velocity")
    if v_max is None:
        # An elastic wave may carry the velocity as an expression of the Lame
        # parameters, so it is sampled in the scalar space first.
        velocity = fire.Function(V).interpolate(wave.c).dat.data_ro
        v_max = comm.allreduce(
            float(velocity.max()) if velocity.size else 0.0, op=_max_op()
        )
    gamma_max = 3.0 * v_max * np.log(1.0 / reflection) / (2.0 * pad)

    z, x = fire.SpatialCoordinate(mesh)[0], fire.SpatialCoordinate(mesh)[1]
    d_x = fire.max_value(fire.max_value(x_min + pad - x, x - (x_max - pad)), 0.0)
    d_z = fire.max_value(z_min + pad - z, 0.0)
    d = fire.max_value(d_x, d_z) / pad
    return fire.Function(V, name="damping").interpolate(gamma_max * d * d)


def _min_op():
    """MPI minimum reduction.

    Returns
    -------
    mpi4py.MPI.Op
        ``MPI.MIN``.
    """
    from mpi4py import MPI
    return MPI.MIN


def _max_op():
    """MPI maximum reduction.

    Returns
    -------
    mpi4py.MPI.Op
        ``MPI.MAX``.
    """
    from mpi4py import MPI
    return MPI.MAX
