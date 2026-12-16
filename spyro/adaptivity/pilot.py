"""Two-level pilot: trace-error estimate and adjoint error indicator.

The pilot of a mesh :math:`M_h` solves the forward problem on :math:`M_h` and
on its uniform refinement :math:`M_f` (each triangle split in four), with the
same element and the same time step. The relative difference of the receiver
traces, restricted to a time window, estimates the discretization error of
:math:`M_h`.

For the adjoint strategy the misfit of the refined solve is the functional

.. math::

    J(u) = \\frac{1}{2} \\sum_n w_n\\, \\Delta t \\sum_r m_{nr}
           \\left(d_{nr}(u) - d_{nr}(P u_h)\\right)^2,

where :math:`d(Pu_h)` are the traces of the prolonged coarse solution sampled
on :math:`M_f`, :math:`m` is the window and :math:`w_n` the trapezoidal
weights. spyro's UFL-derived implemented adjoint
(:func:`~spyro.solvers.backward_time_integration.backward_wave_propagator`
with :attr:`~spyro.utils.typing.AdjointType.UFL_DERIVED_ADJOINT`) differentiates
the residual of one refined time step with respect to its three states and
integrates the exact discrete adjoint backwards, with the misfit injected at
the receivers and no gradient accumulated. Its state at step :math:`n` is
:math:`\\lambda^n` scaled by :math:`-1/\\Delta t` (the injected misfit carries
neither the time step nor the sign of the derivative of :math:`J`); the pilot
rescales it. The
dual-weighted residual of the prolonged coarse trajectory is then localized
on the refined cells :math:`K`,

.. math::

    \\eta_K = \\sum_n R^n_f(P u_h)(\\lambda^n \\psi_K),

with :math:`R^n_f` the residual of the refined explicit step (spyro's own
variational form, without the point source) and :math:`\\psi_K` the
indicator function of :math:`K`. Because the scheme is linear and :math:`J`
quadratic, the identity

.. math::

    \\sum_K \\eta_K - \\sum_n f^n(\\lambda^n) = \\pm 2 J(u_f)

holds to round-off (:math:`f^n` is the point source), and is reported as a
check. With a free surface the Dirichlet nodes carry a zero adjoint, so they
add nothing to :math:`\\eta_K`.

With ``adjoint_localization="interpolant"`` the weight is the interpolation
error of the adjoint instead of the adjoint itself (Becker and Rannacher
2001; Richter and Wick 2015),

.. math::

    \\eta_K = \\sum_n R^n_f(P u_h)\\big((\\lambda^n - P I_h \\lambda^n)
                \\psi_K\\big),

where :math:`I_h` interpolates :math:`\\lambda^n` into the coarse space by
evaluation at the coarse nodes and :math:`P` is the prolongation of the
pilot. The identity above does not hold for this indicator, so only the
ratio :math:`\\sum_K \\eta_K / 2J` is reported, as a diagnostic.

The indicator is only needed to build a new mesh. With
``skip_indicator_below`` the adjoint of a shot is skipped when its trace error
is already below the acceptance threshold, and recomputed only if another shot
ends above it.
"""

from __future__ import annotations

import copy
import gc
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import firedrake as fire
import ufl
from checkpoint_schedules import StorageType
from firedrake.progress_bar import ProgressBar
from mpi4py import MPI
from scipy.spatial import cKDTree

from ..domains.space import create_function_space
from ..solvers.acoustic_wave import AcousticWave
from ..solvers.elastic_wave.isotropic_wave import IsotropicWave
from ..solvers.backward_time_integration import backward_wave_propagator
from ..solvers.checkpointing import State, assign_state, checkpoint_schedule
from ..solvers.ufl_adjoint_stepper import UFLAdjointStepper
from ..utils.typing import AdjointType
from .axes import read_mesh

#: ``window(times, shot)`` returns a boolean array ``(n_times, n_receivers)``.
Window = Callable[[np.ndarray, int], np.ndarray]
#: ``field(z, x)`` in 2D, ``field(z, x, y)`` in 3D, returns a material
#: property at the points.
Field = Callable[..., np.ndarray]
#: Time steps per block of the trace error sums.
TRACE_ERROR_BLOCK = 256


@dataclass
class PilotResult:
    """Outcome of a two-level pilot.

    Parameters
    ----------
    mesh_file : str
        Coarse mesh of the pilot.
    dofs_coarse : int
        Degrees of freedom of the coarse space.
    dofs_fine : int
        Degrees of freedom of the refined space.
    steps : int
        Number of time steps of each solve.
    dt : float
        Common time step (s).
    trace_errors : dict of int to float
        Relative windowed trace error of each shot, coarse versus refined.
    seconds : dict of int to list of float
        Wall time of the refined forward, the coarse forward and the adjoint
        (including the indicator) of each shot.
    centroids : numpy.ndarray or None
        Refined-cell centroids ``(z, x)``, or ``(z, x, y)`` in 3D, gathered
        on rank 0 when an indicator was computed, in the cell order of the
        first ensemble member.
    volumes : numpy.ndarray or None
        Volumes (areas in 2D) of the refined cells, in the order of
        ``centroids``.
    indicators : numpy.ndarray or None
        Cell indicator of each shot, ``(n_shots, n_cells)``, on rank 0, in
        the order of ``centroids`` whichever member propagated the shot.
    identity_ratios : dict of int to float
        :math:`(\\sum_K \\eta_K - \\sum_n f^n(\\lambda^n)) / 2J` of each shot
        with an adjoint (:math:`\\pm 1` up to round-off when accumulating every
        step and localizing with the full adjoint).
    localization_ratios : dict of int to float
        :math:`\\sum_K \\eta_K / 2J` of each shot with an adjoint, a
        diagnostic of the indicator with ``adjoint_localization=
        "interpolant"`` (see :class:`TwoLevelPilot`).
    source_terms : dict of int to float
        :math:`\\sum_n f^n(\\lambda^n)` of each shot with an adjoint.
    adjoint_shots : list of int
        Shots whose adjoint and indicator were computed.
    repeated_shots : list of int
        Shots propagated a second time, to compute an adjoint first skipped
        (see :meth:`TwoLevelPilot.run`).
    records : dict of int to tuple of numpy.ndarray
        Coarse and refined receiver records of each shot, kept only when the
        pilot was built with ``keep_records``.
    checkpointing : dict of int to dict
        For each shot whose coarse forward was checkpointed (see
        ``checkpoint_snapshots`` of :class:`TwoLevelPilot`), the counters of
        its :class:`~spyro.solvers.checkpointing.CheckpointManager`:
        ``peak_saved_bytes``, ``forward_steps`` and ``recomputed_steps``.
    """

    mesh_file: str
    dofs_coarse: int
    dofs_fine: int
    steps: int
    dt: float
    trace_errors: dict[int, float] = field(default_factory=dict)
    seconds: dict[int, list[float]] = field(default_factory=dict)
    centroids: np.ndarray | None = None
    volumes: np.ndarray | None = None
    indicators: np.ndarray | None = None
    identity_ratios: dict[int, float] = field(default_factory=dict)
    localization_ratios: dict[int, float] = field(default_factory=dict)
    source_terms: dict[int, float] = field(default_factory=dict)
    adjoint_shots: list[int] = field(default_factory=list)
    repeated_shots: list[int] = field(default_factory=list)
    records: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    checkpointing: dict[int, dict[str, int]] = field(default_factory=dict)

    @property
    def worst_trace_error(self) -> float:
        """Largest trace error over the shots.

        Returns
        -------
        float
            :math:`\\max_s \\eta_s`.
        """
        return max(self.trace_errors.values())


def nodal_velocity(
    function_space: fire.FunctionSpace, velocity: Field
) -> fire.Function:
    """Sample a material callable at the nodes of a function space.

    Parameters
    ----------
    function_space : firedrake.FunctionSpace
        Scalar Lagrange-type space (e.g. KMV).
    velocity : callable
        ``velocity(z, x)`` in 2D, ``velocity(z, x, y)`` in 3D, returning the
        property (a velocity, a density) at the points.

    Returns
    -------
    firedrake.Function
        The property in ``function_space``.
    """
    mesh = function_space.mesh()
    coordinates = fire.Function(
        fire.VectorFunctionSpace(mesh, function_space.ufl_element())
    ).interpolate(mesh.coordinates)
    c = fire.Function(function_space, name="velocity")
    points = coordinates.dat.data_ro_with_halos
    c.dat.data_with_halos[:] = velocity(*points.T)
    return c


def broken_nodes(
    function_space: fire.FunctionSpace,
) -> tuple[fire.FunctionSpace, np.ndarray]:
    """Element-wise copy of a space and the points where its values sit.

    The broken space has the same element as ``function_space`` but no
    continuity: a node shared by several elements has one value in each. To
    tell them apart, each value is placed a tiny step from its node towards
    the centre of its element, so a model with a jump on an edge (in 3D, a
    face) of the mesh, an interface the mesh conforms to, gives each side its
    own value.

    Parameters
    ----------
    function_space : firedrake.FunctionSpace
        Scalar Lagrange-type space (e.g. KMV).

    Returns
    -------
    tuple
        The broken space and the points, ``(n_values, 2)`` in ``(z, x)`` or
        ``(n_values, 3)`` in ``(z, x, y)``, locally owned values and halos.
    """
    mesh = function_space.mesh()
    element = fire.BrokenElement(function_space.ufl_element())
    broken = fire.FunctionSpace(mesh, element)
    vector = fire.VectorFunctionSpace(mesh, element)
    nodes = fire.Function(vector).interpolate(mesh.coordinates)
    centres = fire.Function(vector).interpolate(
        fire.Function(fire.VectorFunctionSpace(mesh, "DG", 0)).interpolate(
            fire.SpatialCoordinate(mesh)
        )
    )
    points = nodes.dat.data_ro_with_halos
    inward = centres.dat.data_ro_with_halos - points
    return broken, points + 1e-6 * inward


def broken_velocity(
    function_space: fire.FunctionSpace,
    velocity: Field,
) -> fire.Function:
    """Sample a material callable element by element.

    Like :func:`nodal_velocity`, in the broken copy of the space (see
    :func:`broken_nodes`): on a mesh that conforms to an interface the
    velocity jumps exactly there instead of ramping over the elements that
    touch it, which keeps the high order of the elements.

    Parameters
    ----------
    function_space : firedrake.FunctionSpace
        Scalar Lagrange-type space (e.g. KMV).
    velocity : callable
        ``velocity(z, x)`` in 2D, ``velocity(z, x, y)`` in 3D; for a jump to
        be sharp it must itself be sharp at the interface (see the
        ``fixed_layer`` of ``VelocityGrid`` and ``VelocityGrid3D``).

    Returns
    -------
    firedrake.Function
        The property in the broken space.
    """
    broken, points = broken_nodes(function_space)
    c = fire.Function(broken, name="velocity")
    c.dat.data_with_halos[:] = velocity(*points.T)
    return c


def _pseudo_random(x: ufl.SpatialCoordinate, phase: float) -> ufl.core.expr.Expr:
    """A deterministic pseudo-random function of the position.

    :math:`\\sin(A \\sin(w \\cdot x + \\phi))` with :math:`A = 43758.5453`
    and :math:`w = (12.9898, 78.233, 37.719)`: the inner sine varies
    smoothly, and its large multiple makes the outer one vary from one node
    to the next as random numbers do.

    Parameters
    ----------
    x : ufl.SpatialCoordinate
        Coordinates of the mesh.
    phase : float
        :math:`\\phi`, one per vector component.

    Returns
    -------
    ufl.core.expr.Expr
        The function, with values in :math:`[-1, 1]`.
    """
    weights = fire.as_vector((12.9898, 78.233, 37.719)[: len(x)])
    return ufl.sin(43758.5453 * ufl.sin(ufl.dot(weights, x) + phase))


def _critical_time_step(
    wave: AcousticWave | IsotropicWave,
    tolerance: float = 1e-6,
    max_iterations: int = 1000,
) -> float:
    """Stability limit of the explicit scheme, by power iteration.

    Estimates :math:`2/\\sqrt{\\lambda_{\\max}(M^{-1}K)}` with the lumped mass
    and the stiffness of the wave's quadrature rule. spyro's own estimator
    (:meth:`~spyro.solvers.wave.Wave.get_and_set_maximum_dt`) assembles SciPy
    matrices from the local part of the operators and fails when the mesh is
    distributed over several processes; this estimate only uses
    matrix-vector products and reductions, so it runs under MPI.

    For the acoustic wave the mass is weighted by :math:`1/c^2` and the
    stiffness is the Laplacian; for the elastic wave the mass is weighted by
    :math:`\\rho` (the same for each component) and the stiffness is
    :math:`\\lambda\\,\\nabla\\cdot u\\,\\nabla\\cdot v + 2\\mu\\,
    \\varepsilon(u):\\varepsilon(v)`.

    The iteration starts from a pseudo-random function of the position
    (:func:`_pseudo_random`) interpolated into the space: the same field
    whatever the partition of the mesh, so the estimate does not depend on
    the partition, up to round-off. It stops once the Rayleigh quotient
    changes by at most ``tolerance`` relative to itself, or after
    ``max_iterations``, and prints the number of iterations and the last
    change. The members of the wave's ensemble then take the smallest of
    their estimates, so that every member propagates with the same step.
    Collective over the ensemble.

    Parameters
    ----------
    wave : AcousticWave or IsotropicWave
        Wave whose mesh, space and material are set.
    tolerance : float, optional
        Relative change of the eigenvalue estimate at which the iteration
        stops. Default ``1e-6``.
    max_iterations : int, optional
        Largest number of power iterations. Default ``1000``.

    Returns
    -------
    float
        Critical time step (s), the same on every ensemble member.
    """
    V = wave.function_space
    v = fire.TestFunction(V)
    u = fire.TrialFunction(V)
    measure = fire.dx(**wave.quadrature_rule)
    x = fire.SpatialCoordinate(V.mesh())
    if isinstance(wave, IsotropicWave):
        ones = fire.Constant((1.0,) * wave.dimension)
        mass = fire.assemble(wave.rho * fire.inner(ones, v) * measure)
        stiffness = (wave.lmbda * fire.div(u) * fire.div(v)
                     + 2.0 * wave.mu * fire.inner(fire.sym(fire.grad(u)),
                                                  fire.sym(fire.grad(v)))) * measure
        start = fire.as_vector(
            [_pseudo_random(x, component) for component in range(wave.dimension)]
        )
    else:
        c = wave.initial_velocity_model
        mass = fire.assemble((1.0 / (c * c)) * v * measure)
        stiffness = fire.inner(fire.grad(u), fire.grad(v)) * measure
        start = _pseudo_random(x, 0.0)
    mass = mass.dat.data_ro.copy()
    vector = fire.Function(V).interpolate(start)
    comm = V.mesh().comm
    eigenvalue = 0.0
    change = np.inf
    iteration = 0
    while change > tolerance and iteration < max_iterations:
        iteration += 1
        product = fire.assemble(fire.action(stiffness, vector)).dat.data_ro
        current = vector.dat.data_ro
        previous = eigenvalue
        eigenvalue = (comm.allreduce(float(np.vdot(current, product)))
                      / comm.allreduce(float(np.vdot(current, mass * current))))
        change = abs(eigenvalue - previous) / eigenvalue
        nxt = product / mass
        vector.dat.data[:] = nxt / np.sqrt(comm.allreduce(float(np.vdot(nxt, nxt))))
    critical = wave.comm.ensemble_comm.allreduce(2.0 / np.sqrt(eigenvalue), op=MPI.MIN)
    fire.PETSc.Sys.Print(
        f"Critical time step {critical:.6e} s: {iteration} power iterations, "
        f"last relative change {change:.1e}."
    )
    return critical


def _align_members(
    parts: Sequence[tuple[np.ndarray, dict]],
    centroids: np.ndarray,
    volumes: np.ndarray,
) -> dict[int, np.ndarray]:
    """Put every ensemble member's cell values in the first member's order.

    Each member distributes its own copy of the mesh, so the partitioner may
    number the same cells differently on each one. The cells of a member are
    matched to the first member's by their centroids.

    Parameters
    ----------
    parts : sequence of tuple
        ``(centroids, values)`` of each member: its refined-cell centroids,
        and its cell values keyed by shot, in the order of those centroids.
    centroids : numpy.ndarray
        Refined-cell centroids of the first member, ``(n_cells, dim)``.
    volumes : numpy.ndarray
        Volumes (areas in 2D) of those cells; the matching tolerance is a
        millionth of the smallest cell's size.

    Returns
    -------
    dict of int to numpy.ndarray
        The values of every shot, in the order of ``centroids``.

    Raises
    ------
    RuntimeError
        If a member's cells are not those of the first member.
    """
    tolerance = 1e-6 * float(np.min(volumes)) ** (1.0 / centroids.shape[1])
    tree = cKDTree(centroids)
    aligned = {}
    for points, values in parts:
        distance, order = tree.query(points)
        if (
            len(points) != len(centroids)
            or distance.max(initial=0.0) > tolerance
            or np.unique(order).size != order.size
        ):
            raise RuntimeError(
                "The ensemble members do not hold the same refined cells."
            )
        for shot, value in values.items():
            aligned[shot] = np.empty_like(value)
            aligned[shot][order] = value
    return aligned


def _trapezoidal_energy(record: np.ndarray) -> float:
    """Sum over the receivers of the trapezoidal time integral of a squared record.

    Equal to ``np.sum(np.trapezoid(record**2, axis=0))`` with a unit step, but
    without the squared copy of the record.

    Parameters
    ----------
    record : numpy.ndarray
        ``(steps, n_receivers)``, with a trailing component axis for a vector
        record.

    Returns
    -------
    float
        :math:`\\sum_r \\sum_n w_n\\, d_{n,r}^2`, with :math:`w_n = 1` and
        :math:`1/2` at the first and last step.
    """
    rows = np.ascontiguousarray(record).reshape(len(record), -1)
    total = float(np.einsum("ij,ij->", rows, rows))
    return total - 0.5 * float(rows[0] @ rows[0] + rows[-1] @ rows[-1])


class InterpolationError:
    """Interpolation error :math:`\\lambda - P I_h \\lambda` of a refined field.

    :math:`I_h` interpolates the refined field into the coarse space by
    evaluation at the coarse nodes (Firedrake's cross-mesh interpolation; the
    KMV degrees of freedom are point values) and :math:`P` prolongs the result
    back onto the refined space, as the pilot prolongs the coarse states.

    Parameters
    ----------
    field : firedrake.Function
        Field on the refined space. It is read at each :meth:`update`.
    coarse_space : firedrake.FunctionSpace
        Coarse space, on the mesh whose uniform refinement carries ``field``.

    Attributes
    ----------
    error : firedrake.Function
        :math:`\\lambda - P I_h \\lambda` on the refined space, as of the
        last :meth:`update`.
    """

    def __init__(self, field: fire.Function, coarse_space: fire.FunctionSpace) -> None:
        self.field = field
        self.error = fire.Function(field.function_space())
        self._coarse = fire.Function(coarse_space)
        self._prolonged = fire.Function(field.function_space())
        self._interpolation = fire.interpolate(field, coarse_space)

    def update(self) -> fire.Function:
        """Recompute the interpolation error of the current field.

        Returns
        -------
        firedrake.Function
            :attr:`error`, overwritten.
        """
        fire.assemble(self._interpolation, tensor=self._coarse)
        fire.prolong(self._coarse, self._prolonged)
        return self.error.assign(self.field - self._prolonged)


class _ReceiverSampler:
    """Sample a field at the receivers, in input order, on every rank.

    Parameters
    ----------
    function_space : firedrake.FunctionSpace
        Space of the sampled field.
    receivers : numpy.ndarray
        Receiver coordinates ``(z, x)``, or ``(z, x, y)`` in 3D.
    vector : bool, optional
        The field is a vector (elastic displacement). Default ``False``.
    """

    def __init__(self, function_space: fire.FunctionSpace,
                 receivers: np.ndarray, vector: bool = False) -> None:
        self.comm = function_space.mesh().comm
        vom = fire.VertexOnlyMesh(function_space.mesh(), np.asarray(receivers))
        space = fire.VectorFunctionSpace if vector else fire.FunctionSpace
        self.points = fire.Function(space(vom, "DG", 0))
        self.ordered = fire.Function(space(vom.input_ordering, "DG", 0))

    def __call__(self, u: fire.Function) -> np.ndarray:
        """Return the values of ``u`` at the receivers.

        Parameters
        ----------
        u : firedrake.Function
            Field to sample.

        Returns
        -------
        numpy.ndarray
            Values in input order, ``(n_receivers,)`` or, for a vector,
            ``(n_receivers, dimension)``, broadcast to all ranks.
        """
        self.points.interpolate(u)
        self.ordered.interpolate(self.points)
        values = self.ordered.dat.data_ro.copy() if self.comm.rank == 0 else None
        return self.comm.bcast(values, root=0)


class TwoLevelPilot:
    """Run two-level pilots on meshes, with spyro's acoustic or elastic solver.

    Each shot is propagated by its own :class:`~spyro.AcousticWave` (or
    :class:`~spyro.IsotropicWave`), built from ``dictionary`` with that single
    source, so every shot has its own adjoint. The elastic wave is selected
    by giving the material as a mapping; its traces are the displacement
    components at the receivers, all of them in the trace error.

    Parameters
    ----------
    dictionary : dict
        spyro model dictionary describing options, acquisition (all sources),
        time axis and boundary conditions. Its mesh entries are replaced by
        the pilot's meshes and its time step by the common pilot time step.
        Coordinates are spyro's: ``(z, x)`` in 2D, ``(z, x, y)`` in 3D.
    velocity : callable or mapping
        Acoustic: ``velocity(z, x)``, or ``velocity(z, x, y)`` in 3D (see
        :func:`~spyro.adaptivity.axes.spyro_velocity` for a model sampled in
        ``(x, y, z)``). Elastic: ``{"density": rho, "p_wave_velocity": vp,
        "s_wave_velocity": vs}`` of such callables. Sampled at the nodes of
        the scalar space of both meshes.
    window : callable, optional
        Time-receiver window of the trace error and of the adjoint functional,
        ``window(times, shot)``. ``None`` uses the full traces.
    dt_fraction : float, optional
        Fraction of the critical time step of the refined mesh. Default ``0.5``.
    accumulate_every : int, optional
        Accumulate the indicator every this many steps, weighting each sample
        accordingly. ``1`` (the default) is exact; larger values are cheaper
        and approximate.
    progress_bar : bool, optional
        Show Firedrake's progress bar during the backward propagation of each
        adjoint, on rank 0. Default ``False``.
    keep_records : bool, optional
        Keep the receiver records of both levels in the result, for callers
        that measure the trace error in a norm of their own. Default ``False``.
    discontinuous_velocity : bool, optional
        Sample the material element by element
        (:func:`broken_velocity`), so that it jumps exactly on the interfaces
        the meshes conform to. ``False`` (the default) samples it at the
        nodes of the continuous space, where a jump becomes a ramp over the
        elements that touch it.
    ensemble : firedrake.Ensemble, optional
        Shot parallelism: each member of the ensemble propagates the shots
        ``s`` with ``s % members == member`` (:attr:`local_shots`) on its own
        processes (``ensemble.comm``), and the results of all the shots are
        gathered on every member. The number of shots must be a multiple of
        the number of members. ``None`` (the default) propagates every shot
        on all the processes.
    checkpoint_snapshots : int, optional
        Checkpoint the coarse forward of a shot with an adjoint instead of
        storing all its states: a
        :class:`~checkpoint_schedules.MixedCheckpointSchedule` keeps this
        many restart pairs, and the reverse sweep of the refined adjoint
        recomputes the coarse states in between (see
        :mod:`spyro.solvers.checkpointing`). ``None`` (the default) stores
        every coarse state.
    checkpoint_storage : checkpoint_schedules.StorageType, optional
        Where the checkpoints are kept, ``RAM`` (the default) or ``DISK``
        (in the system's temporary directory). Ignored without
        ``checkpoint_snapshots``.
    dt_rule : callable, optional
        ``dt_rule(critical)`` gives the common time step from the critical
        step of the refined mesh, instead of ``dt_fraction * critical``; for
        instance a step that divides the output interval, as the article's
        code chooses it, or a fixed step. ``None`` (the default) uses
        ``dt_fraction``.
    adjoint_localization : {"full", "interpolant"}, optional
        Weight of the localized residual: the adjoint :math:`\\lambda^n`
        (``"full"``, the default) or its interpolation error
        :math:`\\lambda^n - P I_h \\lambda^n`, with :math:`I_h` the
        interpolation into the coarse space at its nodes (``"interpolant"``).

    Raises
    ------
    NotImplementedError
        If the dictionary selects a PML, whose residual is not localized
        here.
    ValueError
        If shots cannot be shared equally, or the localization is unknown.

    Notes
    -----
    A mesh file is read by :func:`~spyro.adaptivity.axes.read_mesh`: a 3D
    femwavemesh mesh, written in ``(x, y, z)``, is permuted into spyro's
    ``(z, x, y)``.
    """

    def __init__(
        self,
        dictionary: dict,
        velocity: Field | Mapping[str, Field],
        window: Window | None = None,
        dt_fraction: float = 0.5,
        accumulate_every: int = 1,
        progress_bar: bool = False,
        keep_records: bool = False,
        discontinuous_velocity: bool = False,
        ensemble: fire.Ensemble | None = None,
        checkpoint_snapshots: int | None = None,
        checkpoint_storage: StorageType = StorageType.RAM,
        dt_rule: Callable[[float], float] | None = None,
        adjoint_localization: str = "full",
    ) -> None:
        abc = dictionary.get("absorving_boundary_conditions", {})
        if abc.get("status", False) and str(abc.get("abc_type")).lower() == "pml":
            raise NotImplementedError("The adjoint indicator does not support PML.")
        if accumulate_every < 1:
            raise ValueError("accumulate_every must be a positive integer.")
        if adjoint_localization not in ("full", "interpolant"):
            raise ValueError(
                f"Unknown adjoint localization {adjoint_localization!r}: "
                "expected 'full' or 'interpolant'."
            )
        self.adjoint_localization = adjoint_localization
        self.checkpoint_snapshots = checkpoint_snapshots
        self.checkpoint_storage = checkpoint_storage
        self.discontinuous_velocity = discontinuous_velocity
        self.dictionary = copy.deepcopy(dictionary)
        self.velocity = velocity
        self.elastic = isinstance(velocity, Mapping)
        self.window = window
        self.dt_fraction = dt_fraction
        self.dt_rule = dt_rule
        self.accumulate_every = accumulate_every
        self.progress_bar = progress_bar
        self.keep_records = keep_records
        acquisition = self.dictionary["acquisition"]
        self.sources = [tuple(s) for s in acquisition["source_locations"]]
        self.receivers = np.asarray(acquisition["receiver_locations"], dtype=float)
        self.final_time = float(self.dictionary["time_axis"]["final_time"])
        self.ensemble = ensemble
        members = 1 if ensemble is None else ensemble.ensemble_comm.size
        if self.number_of_shots % members:
            raise ValueError(
                f"{self.number_of_shots} shots cannot be shared "
                f"equally by {members} ensemble members."
            )

    @property
    def local_shots(self) -> list[int]:
        """Shots propagated by this ensemble member.

        Returns
        -------
        list of int
            Every shot without an ensemble; otherwise those of this member.
        """
        if self.ensemble is None:
            return list(range(self.number_of_shots))
        members = self.ensemble.ensemble_comm.size
        member = self.ensemble.ensemble_comm.rank
        return [
            shot for shot in range(self.number_of_shots) if shot % members == member
        ]

    def gather_shots(self, values: dict) -> dict:
        """Share per-shot results between the ensemble members.

        Parameters
        ----------
        values : dict
            Results of the local shots, keyed by shot.

        Returns
        -------
        dict
            Results of every shot, on every member; ``values`` itself without
            an ensemble.
        """
        if self.ensemble is None:
            return values
        merged = {}
        for part in self.ensemble.ensemble_comm.allgather(values):
            merged.update(part)
        return dict(sorted(merged.items()))

    def shot_records(self, mesh: fire.MeshGeometry, dt: float) -> dict[int, np.ndarray]:
        """Propagate every shot, shared by the ensemble members.

        Parameters
        ----------
        mesh : firedrake.MeshGeometry
            Mesh from :meth:`load_meshes`.
        dt : float
            Time step (s).

        Returns
        -------
        dict of int to numpy.ndarray
            Record of each shot (see :meth:`shot_record`), on every process.
        """
        return self.gather_shots(
            {shot: self.shot_record(shot, mesh, dt) for shot in self.local_shots}
        )

    @property
    def number_of_shots(self) -> int:
        """Number of sources of the acquisition.

        Returns
        -------
        int
            Number of shots.
        """
        return len(self.sources)

    def _wave(
        self, shot: int | None, mesh: fire.MeshGeometry | None
    ) -> AcousticWave | IsotropicWave:
        """Build the wave of one shot, or of every shot, optionally on a mesh.

        Parameters
        ----------
        shot : int or None
            Source index; ``None`` builds one wave with every source, each
            propagated on its own, by the ensemble member of
            :attr:`local_shots`.
        mesh : firedrake.MeshGeometry or None
            Mesh to use; ``None`` leaves the wave without a mesh.

        Returns
        -------
        AcousticWave or IsotropicWave
            The wave, with its material set when a mesh is given.
        """
        dictionary = copy.deepcopy(self.dictionary)
        if self.ensemble is None:
            dictionary["parallelism"] = {"type": "spatial"}
        elif shot is None:
            # One propagation per shot; spyro gives propagation p to member
            # p % members, the distribution of local_shots.
            dictionary["parallelism"] = {
                "type": "custom",
                "shot_ids_per_propagation": [[s] for s in range(self.number_of_shots)],
            }
        else:
            # One wave per shot on the processes of this member: spyro splits
            # COMM_WORLD as the ensemble does, one single-shot propagation
            # per member.
            members = self.ensemble.ensemble_comm.size
            dictionary["parallelism"] = {
                "type": "custom",
                "shot_ids_per_propagation": [[0]] * members,
            }
        dictionary["acquisition"]["source_locations"] = (
            self.sources if shot is None else [self.sources[shot]]
        )
        dictionary["acquisition"]["use_vertex_only_mesh"] = True
        dictionary["mesh"] = {**dictionary.get("mesh", {}),
                              "mesh_type": "user_mesh", "mesh_file": None}
        dictionary["time_axis"]["gradient_sampling_frequency"] = 1
        dictionary["time_axis"]["output_frequency"] = 10**9
        wave = (IsotropicWave if self.elastic else AcousticWave)(dictionary=dictionary)
        if mesh is None:
            return wave
        wave.set_mesh(user_mesh=mesh)
        space = (
            create_function_space(mesh, wave.method, wave.degree)
            if self.elastic
            else wave.function_space
        )
        material = self.velocity if self.elastic else {"velocity": self.velocity}
        sample = broken_velocity if self.discontinuous_velocity else nodal_velocity
        fields = {name: sample(space, values) for name, values in material.items()}
        if self.elastic:
            wave.input_dictionary["synthetic_data"] = {
                "type": "object",
                "real_velocity_file": None,
                **fields,
            }
            wave.initialize_physical_parameters()
        else:
            wave.set_initial_velocity_model(velocity_model_function=fields["velocity"])
        return wave

    def load_meshes(self, mesh_file: str, levels: int = 0
                    ) -> list[fire.MeshGeometry]:
        """Read a mesh and its uniform refinements on the pilot's processes.

        The meshes stay valid for later calls of :meth:`critical_time_step`
        and :meth:`shot_record`, until this method is called again.

        Parameters
        ----------
        mesh_file : str
            femwavemesh gmsh file (see :func:`~spyro.adaptivity.axes.read_mesh`).
        levels : int, optional
            Number of uniform refinements. Default ``0``.

        Returns
        -------
        list of firedrake.MeshGeometry
            The mesh followed by its ``levels`` refinements.
        """
        # Every spyro wave installs a new ensemble and drops the previous one,
        # so the meshes live on an ensemble held by the pilot.
        self._ensemble = self._wave(0, None).comm
        mesh = read_mesh(mesh_file, self._ensemble.comm)
        if levels == 0:
            return [mesh]
        return list(fire.MeshHierarchy(mesh, levels))

    def critical_time_step(self, mesh: fire.MeshGeometry) -> float:
        """Stability limit of the explicit scheme on a mesh.

        Parameters
        ----------
        mesh : firedrake.MeshGeometry
            Mesh from :meth:`load_meshes`.

        Returns
        -------
        float
            Critical time step (s), by power iteration, the same on every
            ensemble member (see :func:`_critical_time_step`).
        """
        wave = self._wave(0, mesh)
        dt = _critical_time_step(wave)
        del wave
        gc.collect()
        return dt

    def shot_record(self, shot: int, mesh: fire.MeshGeometry, dt: float
                    ) -> np.ndarray:
        """Propagate one shot and return its receiver record.

        Parameters
        ----------
        shot : int
            Source index.
        mesh : firedrake.MeshGeometry
            Mesh from :meth:`load_meshes`.
        dt : float
            Time step (s).

        Returns
        -------
        numpy.ndarray
            ``(steps, n_receivers)``; sample ``n`` is the state at
            ``(n + 1) dt``, the same on every process.
        """
        wave = self._wave(shot, mesh)
        wave.dt = dt
        wave.store_forward_time_steps = False
        wave.forward_solve()
        record = np.array(wave.forward_solution_receivers)
        del wave
        gc.collect()
        return record

    def _mask(self, shot: int, steps: int, dt: float) -> np.ndarray:
        """Window of one shot on the record time axis.

        Parameters
        ----------
        shot : int
            Source index.
        steps : int
            Number of recorded steps.
        dt : float
            Time step.

        Returns
        -------
        numpy.ndarray
            Boolean array ``(steps, n_receivers)``.
        """
        if self.window is None:
            return np.ones((steps, len(self.receivers)), dtype=bool)
        # spyro records the state after each step: sample n is at (n + 1) dt.
        return np.asarray(self.window((np.arange(steps) + 1) * dt, shot), dtype=bool)

    def run(
        self,
        mesh_file: str,
        compute_indicator: bool = False,
        skip_indicator_below: float | None = None,
        indicator_shots: Sequence[int] | None = None,
    ) -> PilotResult:
        """Run the pilot of a mesh.

        Parameters
        ----------
        mesh_file : str
            Coarse mesh, a femwavemesh gmsh file (see
            :func:`~spyro.adaptivity.axes.read_mesh`).
        compute_indicator : bool, optional
            Also compute the adjoint indicator. Default ``False``.
        skip_indicator_below : float, optional
            Trace error at or below which the indicator is not needed, because
            the mesh is then accepted. A shot whose error is at most this value
            skips its adjoint; if the worst shot ends above it, the skipped
            shots are propagated again with the adjoint, so the indicator is
            either complete or absent. ``None`` (the default) never skips.
        indicator_shots : sequence of int or None, optional
            Explicit source subset for a selective indicator. All sources run
            both forwards, so ensemble collectives remain matched, but only
            this subset runs an adjoint. Other indicator rows are zero and
            are never repeated. ``None`` preserves the complete-indicator
            policy of ``skip_indicator_below``.

        Returns
        -------
        PilotResult
            Trace errors, costs and, when requested and needed, the indicator.
        """
        # Every spyro wave installs a new ensemble and drops the previous one,
        # so the meshes live on an ensemble held here for the whole run.
        ensemble = self._wave(0, None).comm
        comm = ensemble.comm
        hierarchy = fire.MeshHierarchy(read_mesh(mesh_file, comm), 1)
        coarse_mesh, fine_mesh = hierarchy[0], hierarchy[1]
        result = self._new_result(str(mesh_file), coarse_mesh, fine_mesh)

        cells = {}
        for shot in self.local_shots:
            threshold = skip_indicator_below
            if indicator_shots is not None:
                threshold = -float("inf") if shot in indicator_shots else float("inf")
            cells[shot] = self._run_shot(
                shot, coarse_mesh, fine_mesh, result, compute_indicator, threshold
            )
        self._gather_result(result)
        if not compute_indicator:
            return result
        if indicator_shots is not None:
            # Use owned DG0 entries, rather than the global dimension, when
            # a source has more than one spatial process.
            local_cells = fire.Function(
                fire.FunctionSpace(fine_mesh, "DG", 0)
            ).dat.data_ro.size
            cells = {
                shot: np.zeros(local_cells) if values is None else values
                for shot, values in cells.items()
            }
        skipped = [shot for shot, values in cells.items() if values is None]
        any_skipped = (
            bool(skipped)
            if self.ensemble is None
            else self.ensemble.ensemble_comm.allreduce(len(skipped)) > 0
        )
        if any_skipped and result.worst_trace_error <= skip_indicator_below:
            # The mesh is accepted: no indicator is needed.
            return result
        for shot in skipped:
            result.repeated_shots.append(shot)
            cells[shot] = self._run_shot(shot, coarse_mesh, fine_mesh, result,
                                         True, None)
        self._gather_result(result)

        space = fire.VectorFunctionSpace(fine_mesh, "DG", 0)
        centroids = fire.Function(space).interpolate(
            fire.SpatialCoordinate(fine_mesh)).dat.data_ro.copy()
        volumes = (
            fire.Function(fire.FunctionSpace(fine_mesh, "DG", 0))
            .interpolate(fire.CellVolume(fine_mesh))
            .dat.data_ro.copy()
        )
        local = np.array([cells[shot] for shot in self.local_shots])
        gathered = comm.gather((centroids, local, volumes), root=0)
        if comm.rank == 0:
            centroids = np.concatenate([g[0] for g in gathered])
            volumes = np.concatenate([g[2] for g in gathered])
            member = dict(
                zip(self.local_shots, np.concatenate([g[1] for g in gathered], axis=1))
            )
            if self.ensemble is not None:
                # Every member distributes its own copy of the mesh, and the
                # partitioner (PT-Scotch, for one) need not number the cells
                # alike on every member: each member's values are put in the
                # first member's cell order by matching the centroids.
                parts = self.ensemble.ensemble_comm.gather((centroids, member), root=0)
                member = (
                    {} if parts is None else _align_members(parts, centroids, volumes)
                )
            if member:
                result.centroids = centroids
                result.volumes = volumes
                result.indicators = np.array([member[shot] for shot in sorted(member)])
        return result

    def _gather_result(self, result: PilotResult) -> None:
        """Share the per-shot entries of a result between ensemble members.

        Parameters
        ----------
        result : PilotResult
            Result holding the entries of the local shots.

        Returns
        -------
        None
            ``result`` then holds the entries of every shot.
        """
        if self.ensemble is None:
            return
        for name in (
            "trace_errors",
            "seconds",
            "identity_ratios",
            "localization_ratios",
            "source_terms",
            "records",
            "checkpointing",
        ):
            setattr(result, name, self.gather_shots(getattr(result, name)))
        for name in ("adjoint_shots", "repeated_shots"):
            shots = self.ensemble.ensemble_comm.allgather(getattr(result, name))
            setattr(result, name, sorted({s for part in shots for s in part}))

    def _new_result(self, mesh_file: str, coarse_mesh: fire.MeshGeometry,
                    fine_mesh: fire.MeshGeometry) -> PilotResult:
        """Common time step and space sizes of a pilot, before any shot runs.

        Parameters
        ----------
        mesh_file : str
            Coarse mesh file.
        coarse_mesh : firedrake.MeshGeometry
            Coarse mesh.
        fine_mesh : firedrake.MeshGeometry
            Its uniform refinement.

        Returns
        -------
        PilotResult
            Empty result whose time step is ``dt_fraction`` of the critical
            step of the refined mesh, or given by ``dt_rule``.
        """
        coarse = self._wave(0, coarse_mesh)
        fine = self._wave(0, fine_mesh)
        critical = _critical_time_step(fine)
        dt = (
            self.dt_fraction * critical
            if self.dt_rule is None
            else float(self.dt_rule(critical))
        )
        result = PilotResult(mesh_file=mesh_file,
                             dofs_coarse=coarse.function_space.dim(),
                             dofs_fine=fine.function_space.dim(),
                             # The count the forward takes (time_io).
                             steps=round(self.final_time / dt) + 1, dt=dt)
        del coarse, fine
        gc.collect()
        return result

    def _run_shot(self, shot: int, coarse_mesh: fire.MeshGeometry,
                  fine_mesh: fire.MeshGeometry, result: PilotResult,
                  compute_indicator: bool, skip_below: float | None
                  ) -> np.ndarray | None:
        """Propagate one shot on both levels and, if asked, its adjoint.

        Parameters
        ----------
        shot : int
            Source index.
        coarse_mesh : firedrake.MeshGeometry
            Coarse mesh.
        fine_mesh : firedrake.MeshGeometry
            Its uniform refinement.
        result : PilotResult
            Receives the trace error, the wall times (added to those of an
            earlier run of the same shot) and the adjoint bookkeeping.
        compute_indicator : bool
            Compute the adjoint indicator of the shot.
        skip_below : float or None
            Skip the adjoint when the trace error of the shot is at most this.

        Returns
        -------
        numpy.ndarray or None
            Indicator of the locally owned refined cells, or ``None`` when no
            adjoint was computed.
        """
        coarse = self._wave(shot, coarse_mesh)
        fine = self._wave(shot, fine_mesh)
        coarse.dt = result.dt
        fine.dt = result.dt
        checkpointed = compute_indicator and self.checkpoint_snapshots is not None
        coarse.store_forward_time_steps = compute_indicator and not checkpointed
        mask = self._mask(shot, result.steps, result.dt)
        record = None
        if checkpointed:
            record, observer = self._prolonged_record(fine, result.steps)
            coarse.enable_checkpointing(
                partial(
                    checkpoint_schedule,
                    snapshots=self.checkpoint_snapshots,
                    storage=self.checkpoint_storage,
                ),
                observer=observer,
            )

        t0 = time.perf_counter()
        coarse.forward_solve()
        t1 = time.perf_counter()
        cell_values, t_adjoint = None, 0.0
        if compute_indicator:
            cell_values, t_adjoint = self._refined_with_adjoint(
                shot, coarse, fine, mask, result, skip_below, record
            )
        else:
            fine.forward_solve()
        t2 = time.perf_counter()
        manager = coarse.checkpoint_manager
        if manager is not None:
            # A skipped adjoint leaves the checkpoints of the forward behind.
            manager.close()
            result.checkpointing[shot] = {
                "peak_saved_bytes": manager.peak_saved_bytes,
                "forward_steps": manager.forward_steps,
                "recomputed_steps": manager.recomputed_steps,
            }

        result.trace_errors[shot] = self._trace_error(coarse, fine, mask)
        if self.keep_records:
            result.records[shot] = (
                np.array(coarse.forward_solution_receivers),
                np.array(fine.forward_solution_receivers),
            )
        previous = result.seconds.get(shot, [0.0, 0.0, 0.0])
        result.seconds[shot] = [previous[0] + t2 - t1 - t_adjoint,
                                previous[1] + t1 - t0, previous[2] + t_adjoint]
        if cell_values is not None:
            result.adjoint_shots.append(shot)
        if fine.automated_adjoint is not None:
            fine.automated_adjoint.clear_tape()
        del coarse, fine
        gc.collect()
        return cell_values

    @staticmethod
    def _trace_error(coarse: AcousticWave | IsotropicWave,
                     fine: AcousticWave | IsotropicWave,
                     mask: np.ndarray) -> float:
        """Relative windowed trace error of the coarse level.

        Parameters
        ----------
        coarse : AcousticWave or IsotropicWave
            Coarse wave, already solved.
        fine : AcousticWave or IsotropicWave
            Refined wave, already solved.
        mask : numpy.ndarray
            Window of the shot, ``(steps, n_receivers)``.

        Returns
        -------
        float
            :math:`\\|d_H - d_h\\|_W / \\|d_h\\|_W`.
        """
        d_coarse = coarse.forward_solution_receivers
        d_fine = fine.forward_solution_receivers
        # A vector record has a trailing component axis.
        mask = mask.reshape(mask.shape + (1,) * (np.ndim(d_fine) - mask.ndim))
        # Summed over blocks of time steps, so that no temporary is as large
        # as a record.
        difference, reference = 0.0, 0.0
        for start in range(0, len(d_fine), TRACE_ERROR_BLOCK):
            rows = slice(start, start + TRACE_ERROR_BLOCK)
            window, fine_rows = mask[rows], d_fine[rows]
            difference += float(
                np.sum(np.where(window, d_coarse[rows] - fine_rows, 0.0) ** 2)
            )
            reference += float(np.sum(np.where(window, fine_rows, 0.0) ** 2))
        return float(np.sqrt(difference) / np.sqrt(reference))

    def _prolonged_record(
        self, fine: AcousticWave | IsotropicWave, steps: int
    ) -> tuple[np.ndarray, Callable[[int, fire.Function], None]]:
        """Record of the prolonged coarse trajectory, filled as it is computed.

        With a checkpointed coarse forward the states are not kept, so the
        receivers of the refined mesh sample each state while the forward
        computes it, through the observer of
        :meth:`~spyro.solvers.wave.Wave.enable_checkpointing`.

        Parameters
        ----------
        fine : AcousticWave or IsotropicWave
            Refined wave, whose space receives the prolonged states.
        steps : int
            Number of time steps of the forward.

        Returns
        -------
        record : numpy.ndarray
            ``(steps, n_receivers)`` (with a trailing component axis for the
            elastic wave), zero until the forward runs.
        observer : callable
            ``observer(step, state)`` for the coarse forward.
        """
        sampler = _ReceiverSampler(
            fine.function_space, self.receivers, vector=self.elastic
        )
        components = (fine.dimension,) if self.elastic else ()
        record = np.zeros((steps, len(self.receivers)) + components)
        prolonged = fire.Function(fine.function_space)

        def observer(step: int, state: fire.Function) -> None:
            """Sample the prolonged state that a coarse forward step computed.

            Parameters
            ----------
            step : int
                Forward step.
            state : firedrake.Function
                Coarse state after the step, at ``(step + 1) dt``.

            Returns
            -------
            None
                Row ``step + 1`` of the record is filled.
            """
            # Row n samples the state at n * dt; row 0 is the zero initial
            # condition and the state after the last step is not recorded.
            if step + 1 < steps:
                fire.prolong(state, prolonged)
                record[step + 1] = sampler(prolonged)

        return record, observer

    def _refined_with_adjoint(
        self,
        shot: int,
        coarse: AcousticWave | IsotropicWave,
        fine: AcousticWave | IsotropicWave,
        mask: np.ndarray,
        result: PilotResult,
        skip_below: float | None = None,
        record: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, float]:
        """Refined forward, its implemented adjoint and the cell indicator.

        The indicator is accumulated from a callback on each step of spyro's
        backward propagation, so the adjoint of a step is used as soon as it
        exists and no adjoint trajectory is kept. No gradient is computed, so
        the refined forward states are not stored.

        The coarse states come either from those the coarse forward stored,
        or, when it was checkpointed, from its
        :class:`~spyro.solvers.checkpointing.CheckpointManager`: the manager
        then drives the reverse sweep, recomputing the coarse forward between
        its checkpoints, and hands each step's three coarse states to a
        :class:`~spyro.solvers.ufl_adjoint_stepper.UFLAdjointStepper` of the
        refined wave. Both give the same indicator.

        Parameters
        ----------
        shot : int
            Source index.
        coarse : AcousticWave or IsotropicWave
            Coarse wave, already solved, with its states stored or
            checkpointed.
        fine : AcousticWave or IsotropicWave
            Refined wave, not yet solved.
        mask : numpy.ndarray
            Window of the shot, ``(steps, n_receivers)``.
        result : PilotResult
            Receives the identity check and the source term.
        skip_below : float, optional
            When the trace error of the shot is at most this, the reverse
            sweep is skipped. ``None`` (the default) never skips.
        record : numpy.ndarray, optional
            Record of the prolonged coarse trajectory at the receivers (see
            :meth:`_prolonged_record`); required with a checkpointed coarse
            forward, computed from the stored states otherwise.

        Returns
        -------
        tuple
            Indicator of the locally owned refined cells (``None`` when the
            sweep was skipped) and the wall time of the reverse sweep (s).

        Raises
        ------
        RuntimeError
            If the backward propagation did not visit every step once, in
            reverse order.
        ValueError
            If the coarse forward was checkpointed but no record is given, or
            the record does not have a row per time step.
        """
        V_f = fine.function_space
        manager = coarse.checkpoint_manager
        w_np1, w_n, w_nm1 = (fire.Function(V_f) for _ in range(3))
        if manager is None:
            states = coarse.forward_solution
            steps = len(states)

            def coarse_state(index: int) -> fire.Function:
                """Return a stored coarse state.

                Parameters
                ----------
                index : int
                    Time step of the state.

                Returns
                -------
                firedrake.Function
                    State after forward step ``index``.
                """
                return states[index]

        else:
            if record is None:
                raise ValueError("A checkpointed coarse forward needs its record.")
            steps = manager.trajectory.nsteps
            # The coarse states of the reverse step being processed, by step.
            held: dict[int, State] = {}
            restored = fire.Function(coarse.function_space)

            def coarse_state(index: int) -> fire.Function:
                """Return a coarse state of the current reverse step.

                Parameters
                ----------
                index : int
                    Time step of the state, one of the three of that step.

                Returns
                -------
                firedrake.Function
                    State after forward step ``index``, overwritten by the
                    next call.
                """
                assign_state(restored, held[index])
                return restored

        def prolong(index: int, target: fire.Function) -> None:
            """Prolong a coarse state onto the refined space.

            Parameters
            ----------
            index : int
                Time step of the coarse state; negative steps are the zero
                initial condition.
            target : firedrake.Function
                Refined function that receives the state.

            Returns
            -------
            None
                ``target`` is overwritten.
            """
            if index < 0:
                target.zero()
            else:
                fire.prolong(coarse_state(index), target)

        if record is None:
            sampler = _ReceiverSampler(V_f, self.receivers, vector=self.elastic)
            components = (fine.dimension,) if self.elastic else ()
            record = np.zeros((steps, len(self.receivers)) + components)
            for n in range(steps):
                # Row n of a record samples the state at n * dt, which forward
                # step n - 1 computes; row 0 is the zero initial condition.
                prolong(n - 1, w_np1)
                record[n] = sampler(w_np1)
        elif len(record) != steps:
            raise ValueError(
                f"The record has {len(record)} rows for {steps} time steps."
            )

        fine.real_shot_record = record
        # spyro reads the window one row at a time: a boolean mask serves, and
        # a float copy would add a full record on every process.
        fine.misfit_window = mask
        fine.enable_implemented_adjoint(
            adjoint_type=AdjointType.UFL_DERIVED_ADJOINT)
        # Only the adjoint is needed, not a gradient: no forward states.
        fine.store_forward_time_steps = False
        fine.enable_compute_functional()
        fine.forward_solve()
        if skip_below is not None and self._trace_error(coarse, fine, mask) <= skip_below:
            # The mesh may be accepted: the adjoint is deferred (see :meth:`run`).
            return None, 0.0
        t_start = time.perf_counter()

        Q = fire.FunctionSpace(fine.mesh, "DG", 0)
        psi = fire.TestFunction(Q)
        lam = fire.Function(V_f)
        interpolant = self.adjoint_localization == "interpolant"
        if interpolant:
            interpolation_error = InterpolationError(lam, coarse.function_space)
            weight = interpolation_error.error
        else:
            weight = lam
        test, _ = sorted(fine.lhs.arguments(), key=lambda a: a.number())
        residual = fire.action(fine.lhs, w_np1) - fine.rhs
        residual = ufl.replace(residual, {fine.u_n: w_n, fine.u_nm1: w_nm1,
                                          test: weight * psi})
        buffer = fire.assemble(residual)
        source = fine.sources.source_cofunction()
        wavelet = fine.sources.wavelet
        comm = V_f.mesh().comm
        every = self.accumulate_every
        eta = np.zeros(buffer.dat.data_ro.shape[0])
        sweep = {"next": steps - 1, "source": 0.0}
        # The UFL-derived adjoint injects the misfit without the time step and
        # with the opposite sign of dJ/du: its state is -lambda / dt.
        scale = -float(fine.dt)
        # Firedrake draws the bar on rank 0 only; the stand-in it hands the
        # other ranks cannot advance, so they get none.
        bar = (ProgressBar("Adjoint", max=steps)
               if self.progress_bar and fire.COMM_WORLD.rank == 0 else None)

        def accumulate(n: int, adjoint: fire.Function) -> None:
            """Add the contribution of one time step to the indicator.

            Called by spyro's backward propagation right after it solves the
            adjoint of step ``n``, in reverse order of the steps.

            Parameters
            ----------
            n : int
                Time step.
            adjoint : firedrake.Function
                Implemented adjoint of the step, :math:`-\\lambda^n/\\Delta t`.

            Returns
            -------
            None
                The indicator and the source term are updated in place.

            Raises
            ------
            RuntimeError
                If a step is visited out of order.
            """
            if n != sweep["next"]:
                raise RuntimeError(
                    f"The reverse sweep skipped a time step: got {n}, expected "
                    f"{sweep['next']} of {steps}."
                )
            sweep["next"] = n - 1
            lam.assign(scale * adjoint)
            if wavelet[n] != 0.0:
                sweep["source"] += wavelet[n] * comm.allreduce(
                    float(np.vdot(source.dat.data_ro, lam.dat.data_ro)))
            if every == 1:
                # Going backwards, consecutive steps share two states.
                if n == steps - 1:
                    prolong(n, w_np1)
                    prolong(n - 1, w_n)
                else:
                    w_np1.assign(w_n)
                    w_n.assign(w_nm1)
                prolong(n - 2, w_nm1)
            elif n % every == 0:
                prolong(n, w_np1)
                prolong(n - 1, w_n)
                prolong(n - 2, w_nm1)
            if n % every == 0:
                if interpolant:
                    interpolation_error.update()
                fire.assemble(residual, tensor=buffer)
                eta[:] += every * buffer.dat.data_ro
            if bar is not None:
                bar.next()

        # The stored wave functional is summed across ensemble members.
        # The DWR identity of this source needs its local misfit norm.
        functional = 0.5 * float(fine.dt) * _trapezoidal_energy(np.asarray(fine.misfit))
        if fine.point_source_in_form:
            # The residual is localized without the point source, whose term
            # the identity adds separately. backward_wave_propagator switches
            # it off too; a UFLAdjointStepper does not.
            fine.sources.time_function.assign(0.0)
        if manager is None:
            backward_wave_propagator(
                fine,
                adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
                step_callback=accumulate,
                compute_gradient=False,
            )
        else:
            stepper = UFLAdjointStepper(
                fine, compute_gradient=False, step_callback=accumulate
            )

            def reverse(n: int, u_np1: State, u_n: State, u_nm1: State) -> None:
                """Hold the coarse states of a step, then step the adjoint.

                Parameters
                ----------
                n : int
                    Reverse step.
                u_np1 : tuple of numpy.ndarray
                    Coarse state after forward step ``n``.
                u_n : tuple of numpy.ndarray
                    Coarse state after forward step ``n - 1``.
                u_nm1 : tuple of numpy.ndarray
                    Coarse state after forward step ``n - 2``.

                Returns
                -------
                None
                    ``accumulate`` prolongs the states it needs.
                """
                held.clear()
                held.update({n: u_np1, n - 1: u_n, n - 2: u_nm1})
                # Without a gradient the stepper does not read the states.
                stepper.step(n, u_np1, u_n, u_nm1)

            manager.run_reverse(reverse)
            stepper.finish()
        if bar is not None:
            bar.finish()
        if sweep["next"] != -1:
            raise RuntimeError("The backward propagation did not reach the first step.")

        two_j = 2.0 * float(functional)
        localized = comm.allreduce(float(eta.sum()))
        total = localized - sweep["source"]
        result.identity_ratios[shot] = total / two_j if two_j else float("nan")
        result.localization_ratios[shot] = localized / two_j if two_j else float("nan")
        result.source_terms[shot] = sweep["source"]
        return eta, time.perf_counter() - t_start
