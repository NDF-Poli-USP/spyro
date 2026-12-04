r"""FWI with the wave mesh updated between blocks of TAO iterations.

The inversion runs in stages (the bands of a multiscale inversion, or blocks
of iterations of a single band). The model lives on a fixed parameter grid
(:class:`~spyro.reduced_functionals.ParameterGrid`). On each wave mesh the
misfit is spyro's :class:`~spyro.reduced_functionals.FWIReducedFunctional`,
differentiated by the UFL-derived adjoint and measured after the data
processing :class:`~spyro.reduced_functionals.TraceOperator`, composed with
the projection of the grid onto the mesh
(:class:`~spyro.reduced_functionals.GridReducedFunctional`), and minimized by
TAO's BQNLS through :func:`spyro.tools.optimization.minimize_with_tao`. The
wave is acoustic, with the velocity as the control, or isotropic elastic,
with :math:`v_s` (and optionally :math:`v_p`) as the controls and the density
fixed.

An audit measures the error of the discrete operator the inversion actually
uses: the misfit of the mesh :math:`H` at its own time step :math:`\Delta t`,
with its own transfer of the model and data processing :math:`B_s`, against
the misfit of its uniform refinement :math:`h` at :math:`\Delta t/2`. With
:math:`d` the traces of each,

.. math::

    E_s = \|B_s(d_{H,\Delta t} - d_{h,\Delta t/2})\|, \qquad
    R_s = \|B_s d_{H,\Delta t} - B_s d_{obs,s}\|, \qquad
    \tau_s = \min(\varepsilon_{\max} \|B_s d_{obs,s}\|,\
    \kappa \max(R_s, \sigma_s)),

with :math:`\sigma_s` the noise level, and, for the step of the optimizer,

.. math::

    e_g = \|P(g_H) - P(g_h)\|_M \le \xi \|P(g_H)\|_M,

with :math:`g` the gradients on the grid, :math:`P` the removal of the
components of the active bounds and :math:`M` the lumped mass of the grid,
the metric of BQNLS. The first criterion bounds the modelling error by a
fraction of the residual and of the noise (the discrepancy side of iterative
regularization); the second keeps the coarse gradient a descent direction of
the refined problem (inexact-gradient optimization). The worst ratio,
:math:`\rho = \max(\max_s E_s/\tau_s,\ e_g/(\xi\|P g_H\|))`, accepts a new
mesh when :math:`\rho \le \theta` and fails an audit when :math:`\rho > 1`.
A third solve, of the mesh at :math:`\Delta t/2`, splits :math:`E_s` into a
time part and a space part: a failure dominated by time halves the time step
instead of refining the mesh.

Flow:

1. *Start of the inversion.* An initial phase raises the cells per
   wavelength of a uniform mesh until the two-level pilot is reliable
   (relative error at most ``eta_reliable``). It runs only once.
2. *Start of each stage.* The pilot on the current mesh and model gives the
   adjoint indicator; the audit gives the error. A new mesh is designed from
   the indicator, with the budget predicted from the error (it may go up or
   down), and verified by the audit, growing the budget until it is
   accepted. With ``design_each_stage=False`` this happens at the first
   stage only, at the starting model, and the later stages keep its mesh.
3. *Inside a stage.* TAO runs on the accepted mesh. After each accepted
   iterate the ratio is *predicted* from quantities TAO already has: on a
   fixed mesh :math:`E_s` and :math:`e_g` change slowly, while
   :math:`R_s \approx R_s^{a}\sqrt{J/J^{a}}` follows the misfit and the
   gradient norm is TAO's own (superscript :math:`a`: the last audit). An
   audit runs when the predicted ratio exceeds ``predict_threshold`` or
   ``audit_every`` iterations have passed; a failed audit ends TAO at that
   iterate and the mesh is refined, never coarser than the current one
   anywhere, and verified. The mesh is coarsened only at the start of a
   stage.
4. *Every change of mesh or time step* starts a new TAO solve from the
   current model: the functional and the gradient are evaluated again and
   the quasi-Newton history restarts (BQNLS resets it at every solve).
5. *Stopping.* With ``discrepancy`` the stage ends when the residual falls
   to :math:`\tau_D\|\sigma + E\|` (discrepancy principle with the
   modelling error).

Mesh, time step and data processing are fixed during a line search by
construction: each trial point of BQNLS is a solve of the functional of the
current mesh, whose time step is stable for every model inside the bounds.

The tolerance parameters (``kappa``, ``theta``, ``xi``, ``epsilon_max``, the
noise level) are proposals to calibrate, not approved criteria.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TypeVar

import numpy as np
import firedrake as fire
from pyadjoint.enlisting import Enlist
from femwavemesh import (
    AdaptiveSizeField,
    RectangularDomain,
    VelocityGrid,
    count_kmv_dofs,
    cpw_size,
    dof_calibration,
    fit_to_budget,
    generate_mesh,
    local_mesh_size,
    read_triangulation,
)

from ..reduced_functionals import (
    FWIReducedFunctional,
    GridProjection,
    GridReducedFunctional,
    ObservedData,
    ParameterGrid,
    TraceOperator,
)
from ..tools.optimization import minimize_with_tao
from ..utils.typing import (
    AcousticMaterialParameter,
    AdjointType,
    ElasticMaterialParameter,
)
from .pilot import Field, PilotResult, TwoLevelPilot, Window
from .size_fields import adjoint_density, gradient_density

T = TypeVar("T")
#: The parameters of an isotropic elastic material, as the pilot takes them.
_ELASTIC = ("density", "p_wave_velocity", "s_wave_velocity")


def _json_value(value: object) -> object:
    """JSON form of a value that ``json`` cannot write by itself.

    Parameters
    ----------
    value : object
        Value of the report, such as a NumPy scalar or array.

    Returns
    -------
    object
        The Python number, boolean or list of a NumPy value (so that a
        ``numpy.bool_`` is written as ``true``/``false``, not as the text
        ``"True"``), or the text of any other value.
    """
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    return str(value)


@dataclass
class Stage:
    """One stage of the inversion.

    Parameters
    ----------
    max_iterations : int
        Largest number of accepted TAO iterations of the stage, over all its
        meshes.
    cutoff : float, optional
        Cut-off frequency (Hz) of the low-pass filter of the data. ``None``
        (the default) uses the full band; the meshes are then sized by the
        peak frequency of the source.
    controls : tuple of str, optional
        Names of the controls TAO moves in the stage, such as
        ``("s_wave_velocity",)``; the others stay where the previous stage
        left them. ``None`` (the default) moves every control. Alternating
        stages invert the elastic parameters in turn, as the stages of
        :meth:`spyro.solvers.inversion.FullWaveformInversion.run_fwi` do.
    """

    max_iterations: int
    cutoff: float | None = None
    controls: tuple[str, ...] | None = None


@dataclass
class MeshPolicy:
    r"""Parameters of the mesh policy of the inversion.

    Parameters
    ----------
    noise_level : float or sequence of float
        Noise level :math:`\sigma_s` in the norm of the misfit (one value,
        or one per shot). It must be positive: for noise-free synthetic data
        it is a declared absolute floor.
    kappa : float, optional
        Mesh error allowed relative to the residual. Default ``0.1``.
    xi : float or None, optional
        Error of the projected gradient allowed relative to its norm,
        :math:`e_g \le \xi\|P g_H\|_M` (below one, the coarse gradient is a
        descent direction of the refined problem). ``None`` drops the
        gradient criterion and its refined adjoint. Default ``0.5``.
    theta : float, optional
        Margin of the acceptance of a new mesh. Default ``0.8``.
    epsilon_max : float or None, optional
        Cap of the tolerance relative to the observed data; ``None`` removes
        it. Default ``0.05``.
    strategy : str, optional
        Shape of the meshes: ``"adjoint"`` (indicator of the pilot, the
        default), ``"gradient"`` (smoothed gradient of the current model) or
        ``"cpw"`` (uniform cells per wavelength of the current model).
    update_during_iterations : bool, optional
        Audit the mesh inside the stages and refine it when an audit fails.
        ``False`` keeps the mesh verified at the start of each stage until
        the stage ends. Default ``True``.
    design_each_stage : bool, optional
        Design and verify a mesh at the start of every stage, at the model
        the previous stage left. ``False`` does it at the start of the first
        stage only, at the starting model, and keeps that mesh for the later
        stages; with ``update_during_iterations=False`` the mesh then never
        changes after the first design. Every stage needs the same cutoff.
        Default ``True``.
    eta_reliable : float, optional
        Relative pilot error up to which the pilot is trusted. Default ``0.3``.
    cpw_start : float, optional
        First cells per wavelength of the initial phase. Default ``1.33``.
    cpw_factor : float, optional
        Factor of the cells per wavelength in the initial and recovery
        phases. Default ``1.5``.
    cpw_max : float, optional
        Largest cells per wavelength of those phases. Default ``8``.
    cpw_floor : float, optional
        Smallest cells per wavelength of any element at the current model,
        for the designed meshes and for the wavelength monitor. Default
        ``1.33``.
    audit_every : int, optional
        Largest number of iterations between audits inside a stage: the
        predicted ratio assumes the measured errors of the last audit, which
        drift as the model changes. Default ``8``.
    predict_threshold : float, optional
        Predicted ratio above which an audit runs before ``audit_every``
        iterations have passed. Default ``1.0``.
    refine_growth : float, optional
        Smallest growth of the budget of a refinement. Default ``1.5``.
    growth_max : float, optional
        Largest growth of the budget of one mesh. Default ``4``.
    stage_growth_min : float, optional
        Smallest factor of the budget at the start of a stage, where the
        level may go down. Default ``0.5``.
    rate : float, optional
        Convergence rate :math:`p`, error :math:`\sim N^{-p/2}`, used to
        predict a budget. Default ``1.8``.
    max_refinements : int, optional
        Meshes tried to meet the acceptance, per design or refinement.
        Default ``4``.
    max_dofs : int or None, optional
        Largest budget of a mesh. Default ``None``.
    time_split : bool, optional
        Also solve the mesh at half its time step, to split :math:`E_s` into
        a time part and a space part; a failure whose worst shot has more
        time error than space error halves the time step instead of refining
        the mesh. Default ``True``.
    dt_fraction_min : float, optional
        Smallest fraction of the critical time step that halving may reach.
        Default ``0.05``.
    discrepancy : float or None, optional
        :math:`\tau_D`: a stage ends when :math:`\sqrt{2J}` falls to
        :math:`\tau_D\|\sigma + E\|` (the residual of every shot against
        the noise and the modelling error of the last audit). ``None`` (the
        default) runs the iterations of the stage.
    restarts : sequence of int, optional
        Iterations (counted over the stages) at which TAO is restarted on the
        same mesh, without an audit: a control that separates the effect of
        the restarts of the quasi-Newton history from that of the mesh.
        Default ``()``.
    order : float, optional
        Convergence order of the size law. Default ``2.7``.
    smoothing : float or None, optional
        Smoothing length of the densities (km); ``None`` uses
        :math:`60\,\mathrm{m} \times 7/f`. Default ``None``.
    grid_spacing : float, optional
        Spacing of the design grid of the meshes (km). Default ``0.005``.
    cmax_ratio : float, optional
        Largest local refinement relative to a uniform mesh of the same
        budget. Default ``1.25``.
    dof_tolerance : float, optional
        Relative tolerance of the budget of a designed mesh. Default ``0.02``.
    dt_fraction : float, optional
        Fraction of the critical time step at the upper bound of the
        velocity, for the inversion, until a time-dominated failure halves
        it. Default ``0.7``.
    pilot_dt_fraction : float, optional
        Fraction of the critical time step of the refined mesh, for the
        pilot. Default ``0.5``.
    unified_rule : bool, optional
        Keep passing meshes and refine from the current size and density,
        without coarsening. Default ``False`` preserves the original rule.
    growth_min : float, optional
        Minimum budget growth of the unified rule. Default ``1.15``.
    audit_only_on_prediction : bool, optional
        Suppress periodic audits and use only the predicted-ratio trigger.
        Default ``False``; independent of ``unified_rule``.
    """

    noise_level: float | Sequence[float]
    kappa: float = 0.1
    xi: float | None = 0.5
    theta: float = 0.8
    epsilon_max: float | None = 0.05
    strategy: str = "adjoint"
    update_during_iterations: bool = True
    design_each_stage: bool = True
    eta_reliable: float = 0.3
    cpw_start: float = 1.33
    cpw_factor: float = 1.5
    cpw_max: float = 8.0
    cpw_floor: float = 1.33
    audit_every: int = 8
    predict_threshold: float = 1.0
    refine_growth: float = 1.5
    growth_max: float = 4.0
    stage_growth_min: float = 0.5
    rate: float = 1.8
    max_refinements: int = 4
    max_dofs: int | None = None
    time_split: bool = True
    dt_fraction_min: float = 0.05
    discrepancy: float | None = None
    restarts: Sequence[int] = ()
    order: float = 2.7
    smoothing: float | None = None
    grid_spacing: float = 0.005
    cmax_ratio: float = 1.25
    dof_tolerance: float = 0.02
    dt_fraction: float = 0.7
    pilot_dt_fraction: float = 0.5
    unified_rule: bool = False
    growth_min: float = 1.15
    audit_only_on_prediction: bool = False


@dataclass
class MeshMisfit:
    """The misfit on one mesh, as a functional of the grid values.

    Parameters
    ----------
    functional : GridReducedFunctional
        The misfit of every shot, summed over the ensemble.
    names : list of str
        The controls, in the order of the functional.
    dofs : int
        Degrees of freedom of the wave space.
    dt : float
        Time step (s).
    steps : int
        Number of time steps.
    evaluated : dict of str to numpy.ndarray or None
        The model where the functional was last evaluated.
    """

    functional: GridReducedFunctional
    names: list[str]
    dofs: int
    dt: float
    steps: int
    evaluated: dict[str, np.ndarray] | None

    @property
    def misfit(self) -> object:
        """The UFL-derived misfit: the wave, its records and its solves."""
        return self.functional.functional.misfit

    @property
    def solves(self) -> int:
        """Int: Forward and reverse propagations of this ensemble member."""
        return self.misfit.forwards + self.misfit.adjoints

    def evaluate(self, grid: ParameterGrid, model: Mapping[str, np.ndarray]) -> float:
        """Return the misfit at a model, evaluating it only if it moved.

        Parameters
        ----------
        grid : ParameterGrid
            Parameter grid of the controls.
        model : mapping of str to numpy.ndarray
            Value of each control on the grid.

        Returns
        -------
        float
            The misfit summed over every shot.
        """
        current = all(
            self.evaluated is not None
            and np.array_equal(self.evaluated[name], model[name])
            for name in self.names
        )
        if not current:
            controls = [grid.function(model[name]) for name in self.names]
            self.functional(controls[0] if len(controls) == 1 else controls)
            self.evaluated = {name: model[name].copy() for name in self.names}
        return (
            self.misfit.value
            if self.functional.value is None
            else self.functional.value
        )

    def gradients(self, grid: ParameterGrid) -> dict[str, np.ndarray]:
        """Return the derivative of each control on the grid, at the last model.

        Parameters
        ----------
        grid : ParameterGrid
            Parameter grid of the controls.

        Returns
        -------
        dict of str to numpy.ndarray
            The derivative, summed over every shot, of each control.
        """
        derivatives = Enlist(self.functional.derivative())
        return {
            name: grid.to_array(derivative)
            for name, derivative in zip(self.names, derivatives)
        }

    def records(self) -> dict[int, np.ndarray]:
        """Return the receiver records of the last evaluation, by shot.

        Returns
        -------
        dict of int to numpy.ndarray
            This ensemble member's shots.
        """
        return {shots[0]: record for shots, record in self.misfit.records.items()}


def grid_material(
    grid: ParameterGrid,
    model: Mapping[str, np.ndarray | float],
    material: Mapping[str, Field] | None = None,
) -> Field | dict[str, Field]:
    """Return the material of the waves for grid values of the controls.

    Parameters
    ----------
    grid : ParameterGrid
        Parameter grid of the controls.
    model : mapping of str to numpy.ndarray or float
        Value of each control on the grid (a scalar is broadcast).
    material : mapping of str to callable, optional
        The elastic parameters that are not controls; ``None`` for an
        acoustic wave.

    Returns
    -------
    callable or dict
        The velocity ``(z, x)`` of an acoustic wave; the density and both
        velocities of an elastic one, as :class:`TwoLevelPilot` takes them.
    """
    samplers = {
        name: grid.sampler(np.broadcast_to(np.asarray(values, dtype=float), grid.shape))
        for name, values in model.items()
    }
    if material is None:
        return samplers["p_wave_velocity"]
    return {**material, **samplers}


def mesh_misfit(
    dictionary: dict,
    mesh_file: str,
    grid: ParameterGrid,
    model: Mapping[str, np.ndarray],
    observed: ObservedData,
    operator: TraceOperator,
    upper: Mapping[str, np.ndarray | float],
    material: Mapping[str, Field] | None = None,
    dt_fraction: float = 0.7,
    dt: float | None = None,
    refinements: int = 0,
    store_forward: bool = True,
    gradient_mask: np.ndarray | None = None,
    discontinuous_velocity: bool = False,
    ensemble: fire.Ensemble | None = None,
) -> MeshMisfit:
    """Return the misfit on a mesh as a functional of the grid values.

    The wave carries every shot, each propagated by its ensemble member. The
    misfit is the :class:`FWIReducedFunctional` of the UFL-derived adjoint,
    after the data processing, composed with the lumped :math:`L^2`
    projection of the grid onto the field of each control
    (:class:`GridReducedFunctional`). It is evaluated at ``model`` when it
    is built.

    Parameters
    ----------
    dictionary : dict
        spyro model dictionary (acquisition, time axis, boundaries); its mesh
        entries and time step are replaced.
    mesh_file : str
        Wave mesh (gmsh file in spyro's ``(z, x)`` convention).
    grid : ParameterGrid
        Parameter grid of the controls.
    model : mapping of str to numpy.ndarray
        Value of each control on the grid: ``"p_wave_velocity"`` of an
        acoustic wave; ``"s_wave_velocity"`` and optionally
        ``"p_wave_velocity"`` of an elastic one.
    observed : ObservedData
        Observed records of every shot.
    operator : TraceOperator
        Data processing of the misfit.
    upper : mapping of str to numpy.ndarray or float
        Upper bound of each control, at which the time step is stable.
    material : mapping of str to callable, optional
        The elastic parameters that are not controls; ``None`` (the default)
        for an acoustic wave.
    dt_fraction : float, optional
        Fraction of the critical time step at the upper bounds. Default
        ``0.7``.
    dt : float, optional
        Time step (s) instead of ``dt_fraction`` of the critical one; it must
        be stable at the upper bounds.
    refinements : int, optional
        Uniform refinements of ``mesh_file`` the wave runs on. Default ``0``.
    store_forward : bool, optional
        Keep the forward from an evaluation to its derivative. Default
        ``True``.
    gradient_mask : numpy.ndarray, optional
        Weights of shape ``grid.shape`` that multiply the derivative of every
        control.
    discontinuous_velocity : bool, optional
        Sample the material element by element. Default ``False``.
    ensemble : firedrake.Ensemble, optional
        Shot parallelism, with ``grid`` on ``ensemble.comm``.

    Returns
    -------
    MeshMisfit
        The functional, its controls, its space and time axis.
    """
    elastic = material is not None
    kind = ElasticMaterialParameter if elastic else AcousticMaterialParameter
    builder = TwoLevelPilot(
        dictionary,
        grid_material(grid, upper, material),
        discontinuous_velocity=discontinuous_velocity,
        ensemble=ensemble,
    )
    wave_mesh = builder.load_meshes(str(mesh_file), refinements)[-1]
    if dt is None:
        dt = dt_fraction * builder.critical_time_step(wave_mesh)
    builder.velocity = grid_material(grid, model, material)
    wave = builder._wave(None, wave_mesh)
    wave.dt = dt
    steps = int(wave.number_of_timesteps)
    wave.real_shot_record = np.array(
        [observed.at(shot, steps, dt) for shot in range(builder.number_of_shots)]
    )
    wave.initialize_physical_parameters()
    maps = {}
    for name, values in model.items():
        parameter = kind(name)
        start = wave.physical_parameters[parameter].copy(deepcopy=True)
        maps[parameter] = GridProjection(grid, start.function_space())
        start.dat.data_wo[:] = maps[parameter].apply(values)
        wave.physical_parameters.update(parameter, start)
    misfit = FWIReducedFunctional.from_wave(
        wave,
        AdjointType.UFL_DERIVED_ADJOINT,
        control_parameters=list(maps),
        store_forward=store_forward,
        data_operator=operator,
    )
    names = [parameter.value for parameter in misfit.control_parameter_names]
    functional = GridReducedFunctional(
        misfit,
        [maps[kind(name)] for name in names],
        [model[name] for name in names],
        [gradient_mask] * len(names),
    )
    return MeshMisfit(
        functional,
        names,
        wave.function_space.dim(),
        dt,
        steps,
        {name: np.array(model[name], dtype=float) for name in names},
    )


@dataclass
class Audit:
    r"""Audit of a mesh at a model: the error of its operator and of its gradient.

    Parameters
    ----------
    mesh : str
        Audited mesh.
    dofs : int
        Its degrees of freedom.
    dt : float
        Time step of the inversion on the mesh (s).
    value : float
        Misfit :math:`J_H` of the mesh at the model.
    errors : list of float
        :math:`E_s` of each shot (mesh at :math:`\Delta t` against its
        refinement at :math:`\Delta t/2`).
    residuals : list of float
        :math:`R_s` of each shot.
    tolerances : list of float
        :math:`\tau_s` of each shot.
    relative_errors : list of float
        :math:`E_s / \|B_s d_h\|` of each shot.
    noise : list of float
        :math:`\sigma_s` of each shot.
    time_errors : list of float or None
        :math:`\|B_s(d_{H,\Delta t} - d_{H,\Delta t/2})\|` of each shot, with
        ``time_split``.
    space_errors : list of float or None
        :math:`\|B_s(d_{H,\Delta t/2} - d_{h,\Delta t/2})\|` of each shot,
        with ``time_split``.
    gradient_error : float or None
        :math:`e_g`, without the gradient criterion ``None``.
    gradient_norm : float or None
        :math:`\|P g_H\|_M`.
    xi : float or None
        :math:`\xi` of the policy.
    work : float
        Degrees of freedom times time steps of every propagation of the audit.
    result : PilotResult or None
        The two-level pilot of the mesh, when one ran (for the indicator and
        the reliability of the design), else ``None``.
    pilot_relative_errors : list of float or None
        Relative trace errors of the pilot, in the norm of the misfit.
    """

    mesh: str
    dofs: int
    dt: float
    value: float
    errors: list[float]
    residuals: list[float]
    tolerances: list[float]
    relative_errors: list[float]
    noise: list[float]
    time_errors: list[float] | None
    space_errors: list[float] | None
    gradient_error: float | None
    gradient_norm: float | None
    xi: float | None
    work: float
    result: PilotResult | None = field(default=None, repr=False)
    pilot_relative_errors: list[float] | None = None

    @property
    def data_ratio(self) -> float:
        r"""Largest :math:`E_s/\tau_s` over the shots.

        Returns
        -------
        float
            The ratio of the modelling error to its tolerance.
        """
        return max(e / t for e, t in zip(self.errors, self.tolerances))

    @property
    def gradient_ratio(self) -> float:
        r""":math:`e_g/(\xi\|P g_H\|_M)`.

        Returns
        -------
        float
            Zero without the gradient criterion; infinite when the projected
            gradient vanishes but its error does not.
        """
        if self.gradient_error is None or self.xi is None:
            return 0.0
        if self.gradient_norm == 0.0:
            return 0.0 if self.gradient_error == 0.0 else math.inf
        return self.gradient_error / (self.xi * self.gradient_norm)

    @property
    def worst_ratio(self) -> float:
        r"""Largest ratio of an error to its tolerance.

        Returns
        -------
        float
            :math:`\rho`; above one, the audit fails.
        """
        return max(self.data_ratio, self.gradient_ratio)

    @property
    def time_dominated(self) -> bool:
        """Whether the worst shot has more time error than space error.

        Returns
        -------
        bool
            ``False`` without ``time_split``, or when the gradient criterion
            is the one that fails.
        """
        if self.time_errors is None or self.gradient_ratio > self.data_ratio:
            return False
        worst = int(np.argmax([e / t for e, t in zip(self.errors, self.tolerances)]))
        return self.time_errors[worst] > self.space_errors[worst]

    def summary(self) -> dict:
        """Numbers of the audit for the report.

        Returns
        -------
        dict
            The per-shot norms, the gradient error and the cost.
        """
        return {
            "mesh": Path(self.mesh).name,
            "dofs": self.dofs,
            "dt": self.dt,
            "J": self.value,
            "E": self.errors,
            "R": self.residuals,
            "tau": self.tolerances,
            "sigma": self.noise,
            "relative_error": self.relative_errors,
            "E_time": self.time_errors,
            "E_space": self.space_errors,
            "gradient_error": self.gradient_error,
            "gradient_norm": self.gradient_norm,
            "worst_E_over_tau": self.data_ratio,
            "gradient_ratio": self.gradient_ratio,
            "worst_ratio": self.worst_ratio,
            "time_dominated": self.time_dominated,
            "pilot_relative_error": self.pilot_relative_errors,
            "work": self.work,
        }


class MeshAdaptiveFWI:
    """FWI whose wave mesh follows the model, acoustic or isotropic elastic.

    Parameters
    ----------
    dictionary : dict
        spyro model dictionary: KMV triangles, acquisition with every source,
        time axis and boundaries. A damping layer is given the largest upper
        bound of :math:`v_p` as its reference velocity, unless it has one, so
        that it is the same for every model the optimizer tries.
    domain : femwavemesh.RectangularDomain
        Padded domain of the meshes.
    grid : ParameterGrid
        Parameter grid of the controls.
    initial_model : numpy.ndarray or mapping
        Starting model on the grid, of shape ``grid.shape``: the velocity
        (km/s) of an acoustic inversion, or, with ``material``, the elastic
        controls keyed by name, ``"s_wave_velocity"`` and optionally
        ``"p_wave_velocity"``.
    observed : ObservedData
        Observed records of every shot.
    stages : sequence of Stage
        Stages of the inversion, in order.
    policy : MeshPolicy
        Parameters of the mesh policy.
    bounds : tuple or mapping
        ``(lower, upper)`` of the velocity, each a scalar or an array of
        shape ``grid.shape``; for an elastic inversion, one such pair per
        control, keyed like ``initial_model``. The upper bounds also set the
        time steps.
    output_dir : str or pathlib.Path
        Directory of the meshes, models and report.
    window : callable, optional
        ``window(times, shot)``, boolean ``(n_times, n_receivers)`` window of
        the misfit and of the pilot. ``None`` uses the full traces.
    conforming_depths : sequence of float, optional
        Depths of horizontal interfaces imposed on every mesh.
    tao_options : dict, optional
        PETSc options of TAO, besides the iteration limit set per stage.
    store_forward : bool, optional
        Keep the forward of every shot from an evaluation of the misfit to
        its derivative (see
        :class:`~spyro.reduced_functionals.FWIReducedFunctional`). Default
        ``True``.
    audit_window : callable, optional
        Window of the traces in the audits of the meshes (pilot errors,
        residuals, tolerances and the adjoint indicator), when it differs
        from the window of the misfit: for example only the reflections
        after the sea floor, while the misfit keeps the full traces.
        ``None`` (the default) uses ``window``.
    gradient_mask : numpy.ndarray, optional
        Weights of shape ``grid.shape`` that multiply the derivative of every
        control (see :class:`~spyro.reduced_functionals.GridReducedFunctional`).
    discontinuous_velocity : bool, optional
        Sample the material element by element in the inversion and in the
        audits (see :class:`~spyro.adaptivity.pilot.TwoLevelPilot`), so that
        the interfaces of ``conforming_depths`` are exact jumps. Default
        ``False``.
    ensemble : firedrake.Ensemble, optional
        Shot parallelism: the members share the shots of the pilots, of the
        audits and of the misfit, which the
        :class:`~spyro.reduced_functionals.FWIReducedFunctional` sums over
        them. ``grid`` must live on ``ensemble.comm``. Every member runs the
        loop and the optimiser on the same totals; the meshes and the files
        are written by the first member. ``None`` (the default) propagates
        every shot on the processes of ``grid``.
    material : mapping, optional
        The elastic parameters that are not controls, ``density`` and, when
        it is not inverted, ``p_wave_velocity``, as callables of ``(z, x)``.
        ``None`` (the default) makes the inversion acoustic.

    Attributes
    ----------
    model : dict of str to numpy.ndarray
        Current value on the grid of each control, keyed by its name.
    bounds : dict of str to tuple
        ``(lower, upper)`` of each control.
    material : dict of str to callable or None
        The elastic parameters that are not controls; ``None`` for an
        acoustic inversion.
    elastic : bool
        Whether the wave is elastic.
    mesh : pathlib.Path or None
        Current wave mesh.
    report : dict
        Events, history and costs, also written to ``report_fwi.json``.

    Raises
    ------
    ValueError
        If the strategy is unknown, the grid is not on the ensemble's spatial
        communicator, a noise level is not positive, the elastic controls
        and material do not make up an isotropic elastic medium with
        :math:`v_s` among the controls, or a stage names no control or one
        that is not a control.

    Notes
    -----
    A control a stage does not move is held by bounds equal to its current
    value in the TAO solves of the stage, and it is left out of the
    projected gradient of the audits. The upper bounds of :attr:`bounds`
    still set the time steps and the damping layer, so the time step of a
    mesh stays stable when a later stage moves that control.
    """

    def __init__(
        self,
        dictionary: dict,
        domain: RectangularDomain,
        grid: ParameterGrid,
        initial_model: np.ndarray | Mapping[str, np.ndarray],
        observed: ObservedData,
        stages: Sequence[Stage],
        policy: MeshPolicy,
        bounds: tuple | Mapping[str, tuple],
        output_dir: str | Path,
        window: Window | None = None,
        conforming_depths: Sequence[float] = (),
        tao_options: dict | None = None,
        store_forward: bool = True,
        audit_window: Window | None = None,
        gradient_mask: np.ndarray | None = None,
        discontinuous_velocity: bool = False,
        ensemble: fire.Ensemble | None = None,
        material: Mapping[str, Field] | None = None,
    ) -> None:
        if policy.strategy not in ("adjoint", "gradient", "cpw"):
            raise ValueError("strategy must be 'adjoint', 'gradient' or 'cpw'.")
        self.elastic = material is not None
        if self.elastic:
            models, self.bounds = dict(initial_model), dict(bounds)
            self.material = dict(material)
            if (
                "s_wave_velocity" not in models
                or set(self.bounds) != set(models)
                or set(models) | set(self.material) != set(_ELASTIC)
                or set(models) & set(self.material)
            ):
                raise ValueError(
                    "An elastic inversion controls s_wave_velocity, and "
                    "optionally p_wave_velocity, each with its bounds; the "
                    "material gives the other parameters of density, "
                    "p_wave_velocity and s_wave_velocity."
                )
        else:
            models = {"p_wave_velocity": initial_model}
            self.bounds = {"p_wave_velocity": tuple(bounds)}
            self.material = None
        #: The parameter that sizes the meshes, the slowest wave's speed.
        self.sizing = "s_wave_velocity" if self.elastic else "p_wave_velocity"
        #: Components of the field: degrees of freedom per scalar one.
        self.components = 2 if self.elastic else 1
        self.domain = domain
        self.z, self.x = domain.grid(policy.grid_spacing)
        self._Z, self._X = np.meshgrid(self.z, self.x, indexing="ij")
        self.interior = domain.in_interior(self._Z, self._X)
        self.dictionary = copy.deepcopy(dictionary)
        layer = self.dictionary["absorving_boundary_conditions"].get("damping_layer")
        if layer is not None and layer.get("reference_velocity") is None:
            # The strength of the layer would otherwise follow the largest
            # velocity of each model, a dependence the derivative lacks.
            layer["reference_velocity"] = self._largest_p_velocity()
        self.grid = grid
        self.model = {
            name: np.array(values, dtype=float).reshape(grid.shape)
            for name, values in models.items()
        }
        self.observed = observed
        self.stages = list(stages)
        for stage in self.stages:
            if stage.controls is not None and (
                not stage.controls or not set(stage.controls) <= set(self.model)
            ):
                raise ValueError(
                    f"A stage moves {stage.controls}; the controls are "
                    f"{sorted(self.model)}."
                )
        #: The controls the current stage moves; the others are held.
        self._moving = frozenset(self.model)
        self.policy = policy
        if not policy.design_each_stage and len({s.cutoff for s in self.stages}) > 1:
            raise ValueError(
                "design_each_stage=False keeps the mesh of the first stage, so "
                "every stage needs the same cutoff."
            )
        self.output_dir = Path(output_dir)
        self.window = window
        self.audit_window = window if audit_window is None else audit_window
        self.gradient_mask = gradient_mask
        self.discontinuous_velocity = discontinuous_velocity
        self.conforming_depths = tuple(conforming_depths)
        self.tao_options = dict(tao_options or {})
        self.store_forward = store_forward
        self.comm = grid.comm
        self.ensemble = ensemble
        if ensemble is not None and ensemble.comm.size != grid.comm.size:
            raise ValueError(
                "The grid must live on the ensemble's spatial "
                "communicator, ensemble.comm."
            )
        #: The member that writes the models, all of its processes.
        self._writer = ensemble is None or ensemble.ensemble_comm.rank == 0
        #: The process that builds the meshes and writes the other files.
        self._root = self.comm.rank == 0 and self._writer
        self.degree = int(dictionary["options"]["degree"])
        self.peak_frequency = float(dictionary["acquisition"]["frequency"])
        shots = len(dictionary["acquisition"]["source_locations"])
        noise = np.broadcast_to(np.asarray(policy.noise_level, dtype=float), (shots,))
        if np.any(noise <= 0.0):
            raise ValueError(
                "The noise level must be positive: without noise, "
                "declare an absolute floor."
            )
        self.noise = noise
        self.pilot = TwoLevelPilot(
            self.dictionary,
            self._material(self.model),
            window=self.audit_window,
            discontinuous_velocity=discontinuous_velocity,
            dt_fraction=policy.pilot_dt_fraction,
            keep_records=True,
            ensemble=ensemble,
        )
        self.mesh = None
        self.dofs = 0
        #: Degrees of freedom of a uniform mesh per (C f)^2 int v^-2.
        self._cpw_calibration = None
        #: Density, reference size and calibration of the stage's design.
        self._design = None
        #: Fraction of the critical time step of the inversion, halved by
        #: the failures dominated by the time error.
        self.dt_fraction = policy.dt_fraction
        #: Functionals of the audits, built once per mesh and time step:
        #: ``(mesh, dt_fraction, cutoff, level) -> MeshMisfit``.
        self._functionals = {}
        #: Last audit: the reference of the predicted ratio.
        self._last_audit = None
        self._meshes = 0
        #: Wall-clock origin of the times of the events.
        self._start = time.perf_counter()
        self.report = {
            "policy": asdict(policy),
            "degree": self.degree,
            "peak_frequency_hz": self.peak_frequency,
            "wave": "elastic" if self.elastic else "acoustic",
            "controls": list(self.model),
            "grid": {"element": grid.element, "shape": grid.shape},
            "events": [],
            "history": [],
        }

    # ------------------------------------------------------------ helpers
    def _largest_p_velocity(self) -> float:
        """Return the largest :math:`v_p` the inversion can reach.

        Returns
        -------
        float
            The largest upper bound of :math:`v_p` when it is a control, or
            the largest value of the fixed :math:`v_p` on the design grid.
        """
        if "p_wave_velocity" in self.bounds:
            return float(np.max(self.bounds["p_wave_velocity"][1]))
        return float(np.max(self.material["p_wave_velocity"](self._Z, self._X)))

    def _material(self, model: Mapping[str, np.ndarray]) -> Field | dict[str, Field]:
        """Return the material of the waves for grid values of the controls.

        Parameters
        ----------
        model : mapping of str to numpy.ndarray
            Value of each control on the grid.

        Returns
        -------
        callable or dict
            See :func:`grid_material`.
        """
        return grid_material(self.grid, model, self.material)

    def _on_root(self, build: Callable[[], T]) -> T:
        """Run ``build`` on the root process and broadcast its result.

        Parameters
        ----------
        build : callable
            Function without arguments.

        Returns
        -------
        T
            The broadcast result.
        """
        comm = self.comm if self.ensemble is None else self.ensemble.global_comm
        value = build() if self._root else None
        return comm.bcast(value, root=0)

    def _log(self, kind: str, **data: object) -> None:
        """Append an event to the report and write it.

        Parameters
        ----------
        kind : str
            Kind of the event.
        **data
            Content of the event.

        Returns
        -------
        None
            ``report_fwi.json`` is rewritten on the root process.
        """
        data = {"elapsed_s": round(time.perf_counter() - self._start, 1), **data}
        self.report["events"].append({"event": kind, **data})
        if self._root:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "report_fwi.json").write_text(
                json.dumps(self.report, indent=1, default=_json_value)
            )
            fire.PETSc.Sys.Print(
                f"[mesh-fwi] {kind}: "
                + ", ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in data.items()
                    if not isinstance(v, (dict, list))
                )
            )

    @cached_property
    def _models_file(self) -> fire.VTKFile:
        """Firedrake.VTKFile: ``models.pvd``, the models with the iteration as time."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return fire.VTKFile(str(self.output_dir / "models.pvd"), comm=self.comm)

    def _save_model(self, iteration: int) -> None:
        """Save the current model as the one of an iteration.

        The model is written as ``model_iter<k>.npz``, one array per control,
        and as a step of ``models.pvd`` with the iteration as its time, so an
        interrupted run keeps its models and ParaView can follow the run.

        Parameters
        ----------
        iteration : int
            Iteration counted over all the stages; 0 is the starting model.

        Returns
        -------
        None
            The files are written by the first ensemble member.
        """
        if self._root:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            np.savez(self.output_dir / f"model_iter{iteration:03d}.npz", **self.model)
        if self._writer:
            # A VTK collection takes the same functions in the same order at
            # every step, while TAO returns the controls in the order of the
            # functional.
            self._models_file.write(
                *(
                    self.grid.function(self.model[name], name=name)
                    for name in sorted(self.model)
                ),
                time=iteration,
            )

    def _velocity(self) -> np.ndarray:
        """Return the current sizing velocity on the design grid of the meshes.

        Returns
        -------
        numpy.ndarray
            :math:`v_p` of an acoustic inversion, :math:`v_s` of an elastic
            one, of shape ``(len(z), len(x))``.
        """
        return self.grid.sampler(self.model[self.sizing])(self._Z, self._X)

    def _smoothing(self, frequency: float) -> float:
        """Smoothing length of the densities.

        Parameters
        ----------
        frequency : float
            Frequency of the stage (Hz).

        Returns
        -------
        float
            Length (km).
        """
        if self.policy.smoothing is not None:
            return self.policy.smoothing
        return 0.06 * 7.0 / frequency

    def _mesh_size(self, mesh: Path) -> tuple[np.ndarray, int]:
        """Local size of a mesh on the design grid and its degrees of freedom.

        Parameters
        ----------
        mesh : pathlib.Path
            Mesh file.

        Returns
        -------
        tuple
            Size ``(len(z), len(x))`` and the dimension of its KMV space.
        """

        def measure() -> tuple[np.ndarray, int]:
            """Read the mesh on rank 0.

            Returns
            -------
            tuple
                Size on the grid and degrees of freedom.
            """
            points, triangles = read_triangulation(mesh)
            return (
                local_mesh_size(points, triangles, self.z, self.x),
                self.components * count_kmv_dofs(triangles, self.degree),
            )

        return self._on_root(measure)

    def _equivalent_cpw(self, dofs: int, frequency: float) -> float:
        """Cells per wavelength of a uniform mesh with a budget.

        Parameters
        ----------
        dofs : int
            Budget.
        frequency : float
            Frequency of the stage (Hz).

        Returns
        -------
        float
            :math:`C` of the uniform mesh with that budget at the current
            model, from the calibration of the first uniform mesh.
        """
        integral = float((self._velocity() ** -2).sum())
        return math.sqrt(dofs / (self._cpw_calibration * integral)) / frequency

    # ------------------------------------------------------------- meshes
    def _new_name(self, tag: str) -> Path:
        """Path of the next mesh.

        Parameters
        ----------
        tag : str
            What the mesh is.

        Returns
        -------
        pathlib.Path
            A new file in the ``meshes`` directory.
        """
        self._meshes += 1
        return self.output_dir / "meshes" / f"m{self._meshes:02d}_{tag}.msh"

    def _cpw_mesh(
        self, cpw: float, frequency: float, cap: np.ndarray | None = None
    ) -> tuple[Path, int]:
        """Build a uniform mesh for the current model.

        Parameters
        ----------
        cpw : float
            Cells per wavelength.
        frequency : float
            Frequency of the stage (Hz).
        cap : numpy.ndarray or None, optional
            Local upper size bound for a unified recovery mesh.

        Returns
        -------
        tuple
            Mesh path and its degrees of freedom.
        """
        path = self._new_name(f"cpw{cpw:.3g}".replace(".", "p"))
        velocity = self._velocity()
        spacing = self.policy.grid_spacing

        def build() -> int:
            """Generate the mesh and count its degrees of freedom.

            Returns
            -------
            int
                Degrees of freedom.
            """
            size = VelocityGrid(
                cpw_size(velocity, cpw, frequency),
                self.z[0],
                self.x[0],
                spacing,
                spacing,
            )
            if cap is not None:
                size = VelocityGrid(
                    np.minimum(cpw_size(velocity, cpw, frequency), cap),
                    self.z[0],
                    self.x[0],
                    spacing,
                    spacing,
                )
            generate_mesh(path, self.domain, size, self.conforming_depths)
            return self.components * count_kmv_dofs(
                read_triangulation(path)[1], self.degree
            )

        dofs = self._on_root(build)
        if self._cpw_calibration is None:
            self._cpw_calibration = dofs / (
                (cpw * frequency) ** 2 * float((velocity**-2).sum())
            )
        return path, dofs

    def _designed_mesh(
        self, tag: str, target: int, frequency: float, cap: np.ndarray | None
    ) -> tuple[Path, int]:
        """Build a mesh from the density of the stage with a budget.

        Parameters
        ----------
        tag : str
            Name of the mesh.
        target : int
            Target number of degrees of freedom.
        frequency : float
            Frequency of the stage (Hz).
        cap : numpy.ndarray or None
            Local size of a mesh the new one may not be coarser than (a
            refinement inside a stage). ``None`` only keeps ``cpw_floor``
            cells per wavelength (a redesign).

        Returns
        -------
        tuple
            Mesh path and its degrees of freedom.
        """
        p = self.policy
        path = self._new_name(tag)
        velocity = self._velocity()
        ceiling = cpw_size(velocity, p.cpw_floor, frequency)
        if cap is not None:
            ceiling = np.minimum(ceiling, cap)
        design = self._design
        if p.unified_rule:
            current_size, current_dofs = self._mesh_size(self.mesh)
            ceiling = np.minimum(ceiling, current_size)
            design = {
                **design,
                "size": current_size,
                "calibration": dof_calibration(
                    current_dofs, current_size, p.grid_spacing
                ),
            }
        equivalent = self._equivalent_cpw(target, frequency)

        def build_uniform() -> int:
            """Generate the uniform mesh, rescaling until it meets the budget.

            Returns
            -------
            int
                Degrees of freedom obtained.
            """
            cpw = max(equivalent, p.cpw_floor)
            dofs = 0
            for _ in range(6):
                size = np.minimum(cpw_size(velocity, cpw, frequency), ceiling)
                generate_mesh(
                    path,
                    self.domain,
                    VelocityGrid(
                        size, self.z[0], self.x[0], p.grid_spacing, p.grid_spacing
                    ),
                    self.conforming_depths,
                )
                dofs = self.components * count_kmv_dofs(
                    read_triangulation(path)[1], self.degree
                )
                if abs(dofs / target - 1.0) <= p.dof_tolerance:
                    break
                cpw *= math.sqrt(target / dofs)
            return dofs

        if p.strategy == "cpw":
            return path, self._on_root(build_uniform)

        def build() -> int:
            """Generate the mesh, rescaling until it meets the budget.

            Returns
            -------
            int
                Degrees of freedom obtained.
            """
            size = AdaptiveSizeField(
                design["density"],
                design["size"],
                self.z,
                self.x,
                p.order,
                ceiling=ceiling,
            )
            size.set_floor(velocity, frequency, equivalent, p.cmax_ratio)

            def mesh(law: AdaptiveSizeField) -> int:
                """Generate the mesh of the law and count its DOFs.

                Parameters
                ----------
                law : femwavemesh.AdaptiveSizeField
                    The law at the scale being tried.

                Returns
                -------
                int
                    Degrees of freedom of the mesh.
                """
                generate_mesh(path, self.domain, law.grid, self.conforming_depths)
                return self.components * count_kmv_dofs(
                    read_triangulation(path)[1], self.degree
                )

            return fit_to_budget(
                size, target, design["calibration"], mesh, p.dof_tolerance
            )

        return path, self._on_root(build)

    # ------------------------------------------------------------- audits
    def _audit_operator(self, operator: TraceOperator) -> TraceOperator:
        """Return the data processing of the audits for the one of a stage.

        Parameters
        ----------
        operator : TraceOperator
            Data processing of the misfit of the stage.

        Returns
        -------
        TraceOperator
            The same filter with the window of the audits.
        """
        if self.audit_window is self.window:
            return operator
        return TraceOperator(
            self.audit_window, operator.cutoff, operator.order, operator.pad_periods
        )

    def _functional(
        self, mesh: Path, operator: TraceOperator, level: str
    ) -> MeshMisfit:
        """Return the misfit on a mesh as a functional of the grid, built once.

        The wave carries every shot, each propagated by its ensemble member;
        the misfit is the :class:`FWIReducedFunctional` of the UFL-derived
        adjoint after the data processing, composed with the projection of
        the grid onto each control's field. The time step of the mesh is the
        fraction of the inversion of its critical step at the upper bounds,
        so every model inside the bounds is stable.

        Parameters
        ----------
        mesh : pathlib.Path
            Wave mesh.
        operator : TraceOperator
            Data processing of the misfit of the stage.
        level : {"coarse", "half", "fine"}
            The mesh at the time step of the inversion; the mesh at half that
            step; its uniform refinement at half that step.

        Returns
        -------
        MeshMisfit
            The functional. Those of other meshes, time steps or stages are
            dropped, so only the current operator's three are kept.
        """
        key = (str(mesh), self.dt_fraction, operator.cutoff)
        if any(cached[:3] != key for cached in self._functionals):
            self._functionals.clear()
            gc.collect()
        if (*key, level) not in self._functionals:
            dt = None
            if level != "coarse":
                dt = 0.5 * self._functional(mesh, operator, "coarse").dt
            # Only the functional of the inversion keeps its forward states
            # from the evaluation to the derivative; the refined one, whose
            # states are four times larger and twice as many, propagates
            # again in its derivative, when the gradient criterion needs it,
            # and the one at half the time step never needs them.
            self._functionals[(*key, level)] = mesh_misfit(
                self.dictionary,
                str(mesh),
                self.grid,
                self.model,
                self.observed,
                operator,
                {name: bounds[1] for name, bounds in self.bounds.items()},
                self.material,
                self.dt_fraction,
                dt,
                int(level == "fine"),
                self.store_forward and level == "coarse",
                self.gradient_mask,
                self.discontinuous_velocity,
                self.ensemble,
            )
        return self._functionals[(*key, level)]

    def _sum_members(self, value: T) -> T:
        """Sum a value of this member's shots over the ensemble.

        Parameters
        ----------
        value : float or numpy.ndarray
            Value of the local shots, the same on the member's processes.

        Returns
        -------
        float or numpy.ndarray
            The total over every shot.
        """
        if self.ensemble is None:
            return value
        return self.ensemble.ensemble_comm.allreduce(value)

    def _free(self, name: str, gradient: np.ndarray) -> np.ndarray:
        """Return the mask of a control's grid values not held by a bound.

        Parameters
        ----------
        name : str
            The control.
        gradient : numpy.ndarray
            Its derivative on the grid at the current model.

        Returns
        -------
        numpy.ndarray
            ``True`` where a step along :math:`-g` stays inside the bounds;
            ``False`` everywhere for a control the current stage holds.
        """
        if name not in self._moving:
            return np.zeros(self.grid.shape, dtype=bool)
        lower, upper = (
            np.broadcast_to(np.asarray(bound, dtype=float), self.grid.shape)
            for bound in self.bounds[name]
        )
        model = self.model[name]
        margin = 1e-10 * np.maximum(np.abs(upper), 1.0)
        at_lower = (model <= lower + margin) & (gradient > 0.0)
        at_upper = (model >= upper - margin) & (gradient < 0.0)
        return ~(at_lower | at_upper)

    def _grid_norm(
        self, gradients: Mapping[str, np.ndarray], free: Mapping[str, np.ndarray]
    ) -> float:
        r"""Return the norm of projected derivatives in the metric of BQNLS.

        Parameters
        ----------
        gradients : mapping of str to numpy.ndarray
            Derivative of each control on the grid.
        free : mapping of str to numpy.ndarray
            Grid values of each control not held by a bound.

        Returns
        -------
        float
            :math:`\|P g\|_M`, with :math:`M` the lumped mass of the grid,
            over every control.
        """
        return math.sqrt(
            sum(
                float((free[name] * gradient**2 / self.grid.lumped_mass).sum())
                for name, gradient in gradients.items()
            )
        )

    @staticmethod
    def _pilot_relative_errors(
        result: PilotResult, operator: TraceOperator
    ) -> list[float]:
        r"""Relative trace errors of a pilot in the norm of the misfit.

        Parameters
        ----------
        result : PilotResult
            Pilot run with ``keep_records``; its records are released.
        operator : TraceOperator
            Data processing of the audits.

        Returns
        -------
        list of float
            :math:`\|B_s(d_H - d_h)\| / \|B_s d_h\|` of each shot, both
            levels at the pilot's common time step.
        """
        relative = []
        for shot in sorted(result.records):
            coarse, fine = result.records[shot]
            coarse = operator.apply(coarse, result.dt, shot)
            fine = operator.apply(fine, result.dt, shot)
            relative.append(
                operator.norm(coarse - fine, result.dt) / operator.norm(fine, result.dt)
            )
        result.records.clear()
        return relative

    def _audit(
        self,
        mesh: Path,
        operator: TraceOperator,
        pilot: bool = False,
        indicator: bool = False,
    ) -> Audit:
        """Audit a mesh at the current model.

        The functional of the mesh at the time step of the inversion is
        compared with the one of its uniform refinement at half that step
        (and, with ``time_split``, with the mesh itself at half the step).
        Both use the transfer of the model and the processing of the misfit,
        so the error is the one of the operator the inversion minimizes.

        Parameters
        ----------
        mesh : pathlib.Path
            Mesh to audit.
        operator : TraceOperator
            Data processing of the stage.
        pilot : bool, optional
            Also run the two-level pilot, whose relative errors decide the
            reliability of a design. Default ``False``.
        indicator : bool, optional
            Also compute the adjoint indicator in the pilot. Default
            ``False``.

        Returns
        -------
        Audit
            Errors, residuals, tolerances and the gradient error. It also
            becomes :attr:`_last_audit`, the reference of the predictions.
        """
        p = self.policy
        audit_operator = self._audit_operator(operator)
        result = relative_pilot = None
        if pilot or indicator:
            self.pilot.velocity = self._material(self.model)
            result = self.pilot.run(str(mesh), compute_indicator=indicator)
            relative_pilot = self._pilot_relative_errors(result, audit_operator)
        levels = ("coarse", "fine", "half") if p.time_split else ("coarse", "fine")
        key = (str(mesh), self.dt_fraction, operator.cutoff)
        # A functional built here is evaluated by its construction: its
        # solves count from zero.
        before = {
            level: (
                self._functionals[(*key, level)].solves
                if (*key, level) in self._functionals
                else 0
            )
            for level in levels
        }
        functionals = {
            level: self._functional(mesh, operator, level) for level in levels
        }
        value = functionals["coarse"].evaluate(self.grid, self.model)
        for level in levels[1:]:
            functionals[level].evaluate(self.grid, self.model)
        gradient_error = gradient_norm = None
        if p.xi is not None:
            coarse_gradient = functionals["coarse"].gradients(self.grid)
            fine_gradient = functionals["fine"].gradients(self.grid)
            free = {
                name: self._free(name, gradient)
                for name, gradient in coarse_gradient.items()
            }
            gradient_norm = self._grid_norm(coarse_gradient, free)
            gradient_error = self._grid_norm(
                {
                    name: coarse_gradient[name] - fine_gradient[name]
                    for name in coarse_gradient
                },
                free,
            )
        coarse = functionals["coarse"]
        dt = coarse.dt
        records = {level: f.records() for level, f in functionals.items()}
        local = {}
        for shot, record in records["coarse"].items():
            d_coarse = audit_operator.apply(record, dt, shot)
            # Row 2k at dt/2 is at the time k dt of row k.
            d_fine = audit_operator.apply(records["fine"][shot], 0.5 * dt, shot)[::2]
            steps = min(len(d_coarse), len(d_fine))
            observed = audit_operator.apply(
                self.observed.at(shot, coarse.steps, dt), dt, shot
            )
            entry = {
                "E": audit_operator.norm(d_coarse[:steps] - d_fine[:steps], dt),
                "R": audit_operator.norm(d_coarse - observed, dt),
                "norm_observed": audit_operator.norm(observed, dt),
                "norm_fine": audit_operator.norm(d_fine[:steps], dt),
            }
            if p.time_split:
                d_half = audit_operator.apply(records["half"][shot], 0.5 * dt, shot)[
                    ::2
                ]
                steps = min(steps, len(d_half))
                entry["E_time"] = audit_operator.norm(
                    d_coarse[:steps] - d_half[:steps], dt
                )
                entry["E_space"] = audit_operator.norm(
                    d_half[:steps] - d_fine[:steps], dt
                )
            local[shot] = entry
        shots = self.pilot.gather_shots(local)
        errors = [shots[s]["E"] for s in sorted(shots)]
        residuals = [shots[s]["R"] for s in sorted(shots)]
        tolerances = []
        for s in sorted(shots):
            tolerance = p.kappa * max(shots[s]["R"], self.noise[s])
            if p.epsilon_max is not None:
                tolerance = min(tolerance, p.epsilon_max * shots[s]["norm_observed"])
            tolerances.append(tolerance)
        work = self._sum_members(
            sum(
                (f.solves - before[level]) * f.dofs * f.steps
                for level, f in functionals.items()
            )
        )
        if result is not None:
            runs = len(result.trace_errors) + len(result.repeated_shots)
            work += (
                result.dofs_coarse + result.dofs_fine
            ) * result.steps * runs + result.dofs_fine * result.steps * len(
                result.adjoint_shots
            )
        audit = Audit(
            str(mesh),
            coarse.dofs,
            dt,
            value,
            errors,
            residuals,
            tolerances,
            [shots[s]["E"] / shots[s]["norm_fine"] for s in sorted(shots)],
            [float(self.noise[s]) for s in sorted(shots)],
            [shots[s]["E_time"] for s in sorted(shots)] if p.time_split else None,
            [shots[s]["E_space"] for s in sorted(shots)] if p.time_split else None,
            gradient_error,
            gradient_norm,
            p.xi,
            float(work),
            result,
            relative_pilot,
        )
        self._last_audit = audit
        return audit

    def _halve_time_step(self) -> bool:
        """Halve the time step of the inversion, within ``dt_fraction_min``.

        Returns
        -------
        bool
            Whether the time step was halved.
        """
        if 0.5 * self.dt_fraction < self.policy.dt_fraction_min:
            return False
        self.dt_fraction *= 0.5
        self._log(
            "time_step",
            dt_fraction=self.dt_fraction,
            note="the failure was dominated by the time error",
        )
        return True

    def _fix_time_error(self, audit: Audit, operator: TraceOperator, tag: str) -> Audit:
        """Halve the time step while a failure is dominated by the time error.

        Parameters
        ----------
        audit : Audit
            Audit of the current mesh.
        operator : TraceOperator
            Data processing of the stage.
        tag : str
            Name of the event of each new audit.

        Returns
        -------
        Audit
            The last audit of the current mesh.
        """
        p = self.policy
        while (
            audit.worst_ratio > p.theta
            and audit.time_dominated
            and self._halve_time_step()
        ):
            audit = self._audit(self.mesh, operator)
            self._log(tag, accepted=audit.worst_ratio <= p.theta, **audit.summary())
        return audit

    def _growth(
        self, audit: Audit, smallest: float, history: Sequence[tuple[int, float]] = ()
    ) -> float:
        r"""Growth of the budget predicted to meet the acceptance.

        Parameters
        ----------
        audit : Audit
            Audit of the mesh the budget grows from.
        smallest : float
            Smallest growth allowed.
        history : sequence of tuple, optional
            DOFs and error ratios of successive meshes at the current model.
            Only the unified rule uses their measured convergence rate.

        Returns
        -------
        float
            :math:`(\rho/\theta)^{2/p}`, clipped.
        """
        p = self.policy
        rate = self._measured_rate(history) if p.unified_rule else p.rate
        predicted = (audit.worst_ratio / p.theta) ** (2.0 / rate)
        return min(max(predicted, smallest), p.growth_max)

    def _measured_rate(self, history: Sequence[tuple[int, float]]) -> float:
        """Measure the spatial rate by the article's two-mesh rule.

        Parameters
        ----------
        history : sequence of tuple
            DOFs and positive error ratios at successive meshes.

        Returns
        -------
        float
            Measured rate in [0.5, 6], or the policy fallback rate.
        """
        if len(history) >= 2:
            (n0, rho0), (n1, rho1) = history[-2:]
            if n1 > n0 and 0 < rho1 < rho0:
                rate = 2 * math.log(rho0 / rho1) / math.log(n1 / n0)
                if 0.5 <= rate <= 6:
                    return rate
        return self.policy.rate

    def _refresh_unified_design(
        self, audit: Audit, operator: TraceOperator, frequency: float
    ) -> None:
        """Rebuild the density and size reference on the mesh being refined.

        Parameters
        ----------
        audit : Audit
            Failed audit on the current mesh and model.
        operator : TraceOperator
            Original data processing.
        frequency : float
            Stage frequency in Hz.

        Returns
        -------
        None
            Updates the design and records its provenance and pilot cost.
        """
        p = self.policy
        size, dofs = self._mesh_size(self.mesh)
        density = None
        work = 0
        active = []
        if p.strategy == "adjoint":
            active = [
                s
                for s, (error, tau) in enumerate(zip(audit.errors, audit.tolerances))
                if error > p.theta * tau
            ]
            if not active and audit.gradient_ratio > p.theta:
                active = list(range(len(audit.errors)))
            self.pilot.velocity = self._material(self.model)
            # Audits without xi retain no forward states. A new pilot is
            # needed for the coarse trajectory used by the DWR residual.
            result = self.pilot.run(
                str(self.mesh), compute_indicator=True, indicator_shots=active
            )
            relative = self._pilot_relative_errors(
                result, self._audit_operator(operator)
            )
            density = self._on_root(
                lambda: adjoint_density(
                    result.centroids,
                    result.indicators,
                    np.array(relative) ** 2,
                    self.z,
                    self.x,
                    self._smoothing(frequency),
                )
            )
            work = (result.dofs_coarse + result.dofs_fine) * result.steps * (
                len(result.trace_errors) + len(result.repeated_shots)
            ) + result.dofs_fine * result.steps * len(result.adjoint_shots)
        elif p.strategy == "gradient":
            density = gradient_density(
                self._velocity(),
                p.grid_spacing,
                self._smoothing(frequency),
                self.interior,
            )
        self._design = {
            "density": density,
            "size": size,
            "calibration": dof_calibration(dofs, size, p.grid_spacing),
        }
        self._log(
            "design_refresh",
            mesh=self.mesh.name,
            dofs=dofs,
            density_sha256=(
                None
                if density is None
                else hashlib.sha256(np.ascontiguousarray(density).tobytes()).hexdigest()
            ),
            indicator_shots=active,
            work=float(work),
        )

    def _verified_mesh(
        self,
        audit: Audit,
        operator: TraceOperator,
        frequency: float,
        tag: str,
        first_growth: float,
        cap: np.ndarray | None,
    ) -> bool:
        r"""Design meshes from the stage's density until one is accepted.

        Parameters
        ----------
        audit : Audit
            Audit of the current mesh.
        operator : TraceOperator
            Data processing of the stage.
        frequency : float
            Frequency of the stage (Hz).
        tag : str
            Name of the meshes.
        first_growth : float
            Smallest growth of the budget of the first mesh.
        cap : numpy.ndarray or None
            See :meth:`_designed_mesh`.

        Returns
        -------
        bool
            Whether the last mesh, now the current one, met
            :math:`\rho \le \theta`. ``False`` when the tries or the
            largest budget ran out.
        """
        p = self.policy
        smallest = first_growth
        history = [(audit.dofs, audit.worst_ratio)]
        for attempt in range(p.max_refinements):
            if p.unified_rule:
                self._refresh_unified_design(audit, operator, frequency)
            growth = self._growth(audit, smallest, history)
            rate = self._measured_rate(history) if p.unified_rule else p.rate
            target = int(audit.dofs * growth)
            limited = p.max_dofs is not None and target >= p.max_dofs
            if limited:
                target = p.max_dofs
            mesh, dofs = self._designed_mesh(f"{tag}{attempt}", target, frequency, cap)
            self.mesh, self.dofs = mesh, dofs
            audit = self._audit(mesh, operator)
            accepted = audit.worst_ratio <= p.theta
            self._log(
                "verification", accepted=accepted, target_dofs=target, **audit.summary()
            )
            fraction = self.dt_fraction
            if not accepted:
                audit = self._fix_time_error(audit, operator, "verification")
                accepted = audit.worst_ratio <= p.theta
            if p.unified_rule:
                measured = audit.summary()
                measured["work"] = 0.0
                self._log("measured_growth", rate_used=rate, growth=growth, **measured)
                if fraction != self.dt_fraction:
                    history.clear()
                history.append((audit.dofs, audit.worst_ratio))
            if accepted:
                return True
            if limited:
                break
            smallest = p.growth_min if p.unified_rule else p.refine_growth
        self._log(
            "unverified_mesh",
            mesh=self.mesh.name,
            dofs=self.dofs,
            note="accuracy not met within the limits; the stage goes "
            "on without further refinement",
        )
        return False

    # ------------------------------------------------------------- stages
    def _initial_mesh(self, operator: TraceOperator, frequency: float) -> None:
        """Raise the cells per wavelength until the pilot is reliable.

        The initial phase of the inversion.

        Parameters
        ----------
        operator : TraceOperator
            Data processing of the first stage.
        frequency : float
            Frequency of the first stage (Hz).

        Returns
        -------
        None
            The last uniform mesh becomes the current one.
        """
        p = self.policy
        cpw = p.cpw_start
        while True:
            self.mesh, self.dofs = self._cpw_mesh(cpw, frequency)
            self.pilot.velocity = self._material(self.model)
            result = self.pilot.run(str(self.mesh))
            relative = self._pilot_relative_errors(
                result, self._audit_operator(operator)
            )
            reliable = max(relative) <= p.eta_reliable
            cost = (
                {
                    "work": float(
                        (result.dofs_coarse + result.dofs_fine)
                        * result.steps
                        * len(result.trace_errors)
                    )
                }
                if p.unified_rule
                else {}
            )
            self._log(
                "initial_phase",
                cpw=cpw,
                reliable=reliable,
                dofs=self.dofs,
                pilot_relative_error=relative,
                **cost,
            )
            if reliable or cpw * p.cpw_factor > p.cpw_max + 1e-9:
                return
            cpw *= p.cpw_factor

    def _start_stage(self, operator: TraceOperator, frequency: float) -> bool:
        """Design and verify the mesh of a stage at the current model.

        Parameters
        ----------
        operator : TraceOperator
            Data processing of the stage.
        frequency : float
            Frequency of the stage (Hz).

        Returns
        -------
        bool
            Whether the mesh of the stage was accepted.
        """
        p = self.policy
        if p.unified_rule:
            return self._start_unified_stage(operator, frequency)
        adjoint = p.strategy == "adjoint"
        audit = self._audit(self.mesh, operator, pilot=True, indicator=adjoint)
        self._log("stage_pilot", **audit.summary())
        while max(audit.pilot_relative_errors) > p.eta_reliable:
            # Recovery: the pilot is not reliable on the current mesh.
            cpw = self._equivalent_cpw(self.dofs, frequency) * p.cpw_factor
            if cpw > p.cpw_max + 1e-9:
                break
            self.mesh, self.dofs = self._cpw_mesh(cpw, frequency)
            audit = self._audit(self.mesh, operator, pilot=True, indicator=adjoint)
            self._log("recovery", cpw=cpw, **audit.summary())
        result = audit.result
        relative = np.array(audit.pilot_relative_errors)
        # The time error is not what a new mesh would fix.
        audit = self._fix_time_error(audit, operator, "stage_pilot")

        size, dofs = self._mesh_size(self.mesh)
        velocity = self._velocity()
        smoothing = self._smoothing(frequency)
        if adjoint:
            density = self._on_root(
                lambda: adjoint_density(
                    result.centroids,
                    result.indicators,
                    relative**2,
                    self.z,
                    self.x,
                    smoothing,
                )
            )
        elif p.strategy == "cpw":
            # The uniform meshes follow the velocity, not a density.
            density = None
        else:
            density = gradient_density(
                velocity, p.grid_spacing, smoothing, self.interior
            )
        self._design = {
            "density": density,
            "size": size,
            # DOFs per unit of sum(h^-2) area, measured on the reference mesh.
            "calibration": dof_calibration(dofs, size, p.grid_spacing),
        }
        return self._verified_mesh(
            audit, operator, frequency, "stage", p.stage_growth_min, cap=None
        )

    def _start_unified_stage(self, operator: TraceOperator, frequency: float) -> bool:
        """Keep an accepted current mesh or refine it without coarsening.

        Parameters
        ----------
        operator : TraceOperator
            Stage data processing.
        frequency : float
            Stage frequency in Hz.

        Returns
        -------
        bool
            Whether the current or refined mesh meets the acceptance margin.
        """
        p = self.policy
        audit = self._audit(self.mesh, operator, pilot=True, indicator=False)
        self._log("stage_pilot", **audit.summary())
        while max(audit.pilot_relative_errors) > p.eta_reliable:
            cpw = self._equivalent_cpw(self.dofs, frequency) * p.cpw_factor
            if cpw > p.cpw_max + 1e-9:
                break
            cap, _ = self._mesh_size(self.mesh)
            self.mesh, self.dofs = self._cpw_mesh(cpw, frequency, cap=cap)
            audit = self._audit(self.mesh, operator, pilot=True, indicator=False)
            self._log("recovery", cpw=cpw, **audit.summary())
        audit = self._fix_time_error(audit, operator, "stage_pilot")
        if audit.worst_ratio <= p.theta:
            accepted = audit.summary()
            accepted["work"] = 0.0
            self._log("stage_current_mesh_accepted", **accepted)
            return True
        cap, _ = self._mesh_size(self.mesh)
        return self._verified_mesh(
            audit, operator, frequency, "stage", p.growth_min, cap
        )

    def _predicted_ratio(self, value: float, gradient_norm: float | None) -> float:
        r"""Ratio of the current iterate predicted from the last audit.

        On a fixed mesh the errors :math:`E_s` and :math:`e_g` change slowly;
        the residuals follow the misfit, :math:`R_s \approx R_s^a
        \sqrt{J/J^a}`, and the gradient norm is TAO's.

        Parameters
        ----------
        value : float
            Misfit at the iterate.
        gradient_norm : float or None
            Norm of the projected gradient at the iterate, in the metric of
            the audits, or ``None`` when unknown.

        Returns
        -------
        float
            The predicted :math:`\rho`.
        """
        p = self.policy
        audit = self._last_audit
        factor = math.sqrt(value / audit.value) if audit.value > 0.0 else 1.0
        ratios = []
        for error, residual, tolerance, noise in zip(
            audit.errors, audit.residuals, audit.tolerances, audit.noise
        ):
            tau = p.kappa * max(residual * factor, noise)
            if p.epsilon_max is not None:
                # The cap is the one of the audit: it does not change.
                cap = (
                    tolerance
                    if tolerance < p.kappa * max(residual, noise)
                    else math.inf
                )
                tau = min(tau, cap)
            ratios.append(error / tau)
        predicted = max(ratios)
        if (
            audit.gradient_error is not None
            and p.xi is not None
            and gradient_norm is not None
        ):
            predicted = max(
                predicted,
                (
                    audit.gradient_error / (p.xi * gradient_norm)
                    if gradient_norm > 0.0
                    else math.inf
                ),
            )
        return predicted

    def _discrepancy_reached(self, value: float) -> bool:
        r"""Whether the residual has fallen to the discrepancy level.

        Parameters
        ----------
        value : float
            Misfit at the iterate.

        Returns
        -------
        bool
            :math:`\sqrt{2J} \le \tau_D \|\sigma + E\|`, with the errors of
            the last audit.
        """
        audit = self._last_audit
        level = math.sqrt(sum((s + e) ** 2 for s, e in zip(audit.noise, audit.errors)))
        return math.sqrt(2.0 * value) <= self.policy.discrepancy * level

    def _optimize(
        self, stage_index: int, operator: TraceOperator, budget: int, may_refine: bool
    ) -> tuple[int, str, Audit | None]:
        """Run TAO on the current mesh until it ends or the mesh must change.

        Parameters
        ----------
        stage_index : int
            Index of the stage.
        operator : TraceOperator
            Data processing of the stage.
        budget : int
            Iterations left in the stage.
        may_refine : bool
            Whether a failed audit may still end TAO to refine the mesh.

        Returns
        -------
        tuple
            Iterations used, why TAO ended (``"tao"``, ``"audit"``,
            ``"discrepancy"`` or ``"restart"``) and the audit that failed, if
            one did.
        """
        p = self.policy
        local = self._functional(self.mesh, operator, "coarse")
        functional = local.functional
        # The functional may have been built at an earlier model: TAO starts
        # from the current one.
        for control, name in zip(Enlist(functional.controls), local.names):
            control.update(self.grid.function(self.model[name]))
        before = local.solves
        state = {
            "iterations": 0,
            "reason": "tao",
            "audit": None,
            "last_audit": 0,
            # TAO's projected gradient norm to the one of the audits.
            "scale": 1.0,
            # Solves of the TAO functional made by the audits.
            "audit_solves": 0,
        }
        offset = len(self.report["history"])
        self._log(
            "tao_start",
            stage=stage_index,
            mesh=self.mesh.name,
            dofs=local.dofs,
            dt=local.dt,
            steps=local.steps,
            iterations_left=budget,
        )

        def record(
            iteration: int, value: float, controls: list, gradient_norm: float
        ) -> bool:
            """Monitor an accepted iterate; ask TAO to stop to change the mesh.

            Parameters
            ----------
            iteration : int
                Iteration of this TAO solve.
            value : float
                Functional at the iterate.
            controls : list of firedrake.Function
                The iterate.
            gradient_norm : float
                TAO's norm of the projected gradient at the iterate.

            Returns
            -------
            bool
                Whether TAO must stop at this iterate.
            """
            self.model = {
                name: self.grid.to_array(control)
                for name, control in zip(local.names, controls)
            }
            state["iterations"] = iteration
            self._save_model(offset + iteration)
            predicted = self._predicted_ratio(value, state["scale"] * gradient_norm)
            self.report["history"].append(
                {
                    "iteration": offset + iteration,
                    "stage": stage_index,
                    "mesh": self.mesh.name,
                    "dofs": local.dofs,
                    "dt": local.dt,
                    "J": float(value),
                    "gradient_norm": float(gradient_norm),
                    "predicted_ratio": predicted,
                }
            )
            self._log(
                "iterate",
                iteration=offset + iteration,
                J=float(value),
                gradient_norm=float(gradient_norm),
                predicted_ratio=predicted,
            )
            if iteration >= budget:
                return False
            if offset + iteration in p.restarts:
                state["reason"] = "restart"
                return True
            if p.discrepancy is not None and self._discrepancy_reached(value):
                state["reason"] = "discrepancy"
                return True
            if not p.update_during_iterations:
                return False
            periodic = (
                not p.audit_only_on_prediction
                and iteration - state["last_audit"] >= p.audit_every
            )
            if predicted > p.predict_threshold or periodic:
                solves = local.solves
                audit = self._audit(self.mesh, operator)
                state["audit_solves"] += local.solves - solves
                state["last_audit"] = iteration
                if audit.gradient_norm and gradient_norm > 0.0:
                    state["scale"] = audit.gradient_norm / gradient_norm
                failed = audit.worst_ratio > 1.0
                self._log(
                    "audit",
                    iteration=offset + iteration,
                    failed=failed,
                    trigger=(
                        "predicted" if predicted > p.predict_threshold else "periodic"
                    ),
                    predicted_ratio=predicted,
                    **audit.summary(),
                )
                if failed and may_refine:
                    state["reason"], state["audit"] = "audit", audit
                    return True
            return False

        # A control the stage holds gets bounds at its current value: TAO
        # leaves it there. Its own bounds keep the time step of the mesh.
        solution = minimize_with_tao(
            functional,
            bounds=[
                (
                    tuple(self._bound(bound) for bound in self.bounds[name])
                    if name in self._moving
                    else tuple(self._bound(self.model[name]) for _ in range(2))
                )
                for name in local.names
            ],
            comm=self.comm,
            options={**self.tao_options, "tao_max_it": budget},
            record=record,
        )
        self.model = {
            name: self.grid.to_array(control)
            for name, control in zip(local.names, solution)
        }
        # TAO leaves the functional at the last point it tried.
        local.evaluated = None
        # The audits evaluate the same functional: their solves are theirs.
        solves = local.solves - before - state["audit_solves"]
        self._log(
            "tao_end",
            stage=stage_index,
            reason=state["reason"],
            iterations=state["iterations"],
            work=float(self._sum_members(solves * local.dofs * local.steps)),
        )
        return state["iterations"], state["reason"], state["audit"]

    def _bound(self, bound: float | np.ndarray) -> float | fire.Function:
        """Return a bound of a control in the form TAO takes.

        Parameters
        ----------
        bound : float or numpy.ndarray
            Scalar, or array of shape ``grid.shape``.

        Returns
        -------
        float or firedrake.Function
            The scalar, or the field in the control space.
        """
        if np.isscalar(bound):
            return float(bound)
        return self.grid.function(bound, name="bound")

    def run(self) -> dict:
        """Run every stage of the inversion.

        Returns
        -------
        dict
            The report, also written to ``report_fwi.json``. The model of
            each stage is saved as ``model_stage<k>.npy``.
        """
        start = self._start = time.perf_counter()
        p = self.policy
        self._save_model(0)
        for index, stage in enumerate(self.stages):
            operator = TraceOperator(self.window, stage.cutoff)
            frequency = stage.cutoff or self.peak_frequency
            self._moving = frozenset(stage.controls or self.model)
            self._log(
                "stage_start",
                stage=index,
                cutoff=stage.cutoff,
                frequency=frequency,
                controls=sorted(self._moving),
            )
            if self.mesh is None:
                self._initial_mesh(operator, frequency)
            if index == 0 or p.design_each_stage:
                verified = self._start_stage(operator, frequency)
            else:
                # The mesh designed at the starting model, and its verdict.
                self._log(
                    "stage_mesh_kept", stage=index, mesh=self.mesh.name, dofs=self.dofs
                )
            budget = stage.max_iterations
            while budget > 0:
                used, reason, audit = self._optimize(index, operator, budget, verified)
                budget -= max(used, 1)
                if reason in ("tao", "discrepancy") or budget <= 0:
                    break
                if reason == "audit":
                    audit = self._fix_time_error(audit, operator, "verification")
                    if audit.worst_ratio > p.theta:
                        cap, _ = self._mesh_size(self.mesh)
                        verified = self._verified_mesh(
                            audit,
                            operator,
                            frequency,
                            "refine",
                            p.growth_min if p.unified_rule else p.refine_growth,
                            cap,
                        )
            if self._root:
                np.savez(self.output_dir / f"model_stage{index}.npz", **self.model)
            # Error of the last mesh at the model the stage ends with.
            audit = self._audit(self.mesh, operator)
            self._log(
                "final_audit",
                stage=index,
                failed=audit.worst_ratio > 1.0,
                **audit.summary(),
            )
        self.report["elapsed_s"] = time.perf_counter() - start
        self._log(
            "end", mesh=self.mesh.name, dofs=self.dofs, dt_fraction=self.dt_fraction
        )
        return self.report
