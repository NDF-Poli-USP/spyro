"""Automatic mesh loop to a trace-error tolerance.

The user gives a tolerance on the relative trace error. Three strategies use
the same pilot, the same estimate and the same stopping rule and differ only
in how the next mesh is chosen:

``cpw``
    raises the cells per wavelength uniformly, :math:`C_{k+1} = C_k
    (N_{k+1}/N_k)^{1/d}`;
``gradient``
    redistributes the budget by the smoothed squared velocity gradient,
    zero in the absorbing pad (with several velocities, as for the elastic
    wave, the sum of the squared relative gradients
    :math:`|\\nabla v|/v` of each);
``adjoint``
    redistributes the budget by the adjoint indicator of the pilot
    (:mod:`spyro.adaptivity.pilot`), each shot normalised and weighted by its
    squared trace error (in 3D, by default, the unweighted density of the
    article's campaign, :func:`~spyro.adaptivity.size_fields.volume_density`).

Iteration :math:`k`, in dimension :math:`d` (:math:`N` the degrees of
freedom, :math:`\\eta \\sim N^{-p/d}`):

1. pilot on :math:`M_k`: :math:`\\eta = \\max_s \\eta_s`, the worst-shot
   relative trace error of :math:`M_k` against its uniform refinement;
2. stop when :math:`\\eta \\le \\theta\\,\\mathrm{tol}`;
3. grow the budget by :math:`\\operatorname{clip}(g_s
   (\\eta/(\\theta\\,\\mathrm{tol}))^{d/p}, g_{\\min}, g_{\\max})`, with the
   rate :math:`p = d \\ln(\\eta_{k-1}/\\eta_k)/\\ln(N_k/N_{k-1})` measured
   between iterations (``p0`` at the start);
4. build :math:`M_{k+1}` with the strategy, conforming to the given
   interfaces.

With ``initial_cpw="auto"`` an initial CPW phase raises :math:`C` from
``cpw_start`` by ``cpw_factor`` until the pilot is reliable
(:math:`\\eta \\le \\eta_{conf}`) or ``cpw_max`` is reached; its last mesh is
the first mesh of the loop, common to the three strategies, and its pilot is
reused when no indicator is needed.

The adjoint is computed only when a new mesh will be built: it is skipped on
the last allowed iteration and, through ``skip_indicator_below``, whenever the
pilot accepts the mesh.

Three rules of the v4 loop of the article's matrix, off by default, are
:class:`LoopParameters` options: the convergence order :math:`q` of the size
law chosen among candidates on the first adaptive refinement
(``order_candidates``), an observed rate clipped to its range instead of
replaced by ``p0`` (``clamp_rate``), and a correction refinement that redoes
the last step towards a lower target when the accepted mesh has much less
error than asked (``correction_theta``). ``max_dofs`` stops the loop before a
coarse mesh larger than the resources allow. :class:`AutomaticMeshAdaptation`
builds triangular meshes; :class:`AutomaticMeshAdaptation3D` builds
tetrahedral ones with the same controller.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TypeVar

import numpy as np
import firedrake as fire
from mpi4py import MPI
from femwavemesh import (
    AdaptiveSizeField,
    BoxDomain,
    CPWSize,
    FacetedSurface,
    RectangularDomain,
    ScatteredSize,
    SizeLaw,
    VelocityGrid,
    VelocityGrid3D,
    count_kmv_dofs,
    cpw_size,
    dof_calibration,
    fit_to_budget,
    generate_mesh,
    generate_mesh_3d,
    local_mesh_size,
    read_tetrahedra,
    read_triangulation,
    size_perturbation,
)

from .axes import to_femwavemesh_axes
from .pilot import PilotResult, TwoLevelPilot
from .size_fields import adjoint_density, gradient_density, volume_density


T = TypeVar("T")

#: Largest number of meshes built to meet the budget of a 3D adaptive mesh.
BUDGET_ATTEMPTS_3D = 6


def _root(value: float, dimension: int) -> float:
    """Return the ``dimension``-th root of a positive number.

    Parameters
    ----------
    value : float
        Positive number.
    dimension : int
        Dimension of the mesh.

    Returns
    -------
    float
        :math:`v^{1/d}`; ``math.sqrt`` in 2D, which keeps the exact arithmetic
        of the 2D loop.
    """
    return math.sqrt(value) if dimension == 2 else value ** (1.0 / dimension)


def _cpw_name(cpw: float, precise: bool) -> str:
    """Name of a uniform-CPW mesh, without extension.

    Parameters
    ----------
    cpw : float
        Cells per wavelength.
    precise : bool
        8 significant digits of :math:`C` instead of 4.

    Returns
    -------
    str
        ``cpw_C`` followed by :math:`C`, with ``p`` for the decimal point.
    """
    digits = 8 if precise else 4
    return f"cpw_C{cpw:.{digits}g}".replace(".", "p")


def fit_cpw_to_budget(
    target: int,
    guess: float,
    build: Callable[[float], int],
    tolerance: float,
    dimension: int,
    attempts: int = 32,
) -> tuple[float, int, list[dict]]:
    r"""Find the cells per wavelength whose mesh has a given number of DOFs.

    Each attempt builds the mesh of a :math:`C` and counts its degrees of
    freedom :math:`N`. Until both a mesh below and one above the target have
    been seen, the next :math:`C` follows :math:`N \propto C^d`:
    :math:`\log C \mathrel{+}= \log(N_{target}/N)/d`; once the target is
    bracketed, :math:`\log C` is bisected. This is the search of the article's
    v4 code (``tune_mesh`` with ``method == "cpw"``).

    Parameters
    ----------
    target : int
        Target number of degrees of freedom.
    guess : float
        First :math:`C` tried.
    build : callable
        ``build(C)`` generates the mesh of ``C`` and returns its degrees of
        freedom.
    tolerance : float
        A mesh is accepted when :math:`|N/N_{target} - 1|` is at most this.
    dimension : int
        Dimension :math:`d` of the mesh.
    attempts : int, optional
        Largest number of meshes built. Default ``32``.

    Returns
    -------
    tuple
        The accepted :math:`C`, its degrees of freedom and the attempts, a
        list of ``{"cpw": C, "dofs": N}`` in the order they were built (the
        last one is the accepted mesh).

    Raises
    ------
    RuntimeError
        When no attempt is within ``tolerance`` of the target.
    """
    log_cpw = math.log(guess)
    below = above = None
    trials = []
    for _ in range(attempts):
        cpw = math.exp(log_cpw)
        dofs = int(build(cpw))
        trials.append({"cpw": cpw, "dofs": dofs})
        if abs(dofs / target - 1.0) <= tolerance:
            return cpw, dofs, trials
        if dofs < target:
            below = log_cpw if below is None else max(below, log_cpw)
        else:
            above = log_cpw if above is None else min(above, log_cpw)
        if below is not None and above is not None:
            log_cpw = 0.5 * (below + above)
        else:
            log_cpw += math.log(target / dofs) / dimension
    raise RuntimeError(
        f"No CPW mesh within {tolerance:g} of {target} DOFs after {attempts} "
        f"attempts: {trials}"
    )


class AdaptationStrategy(StrEnum):
    """How the next mesh of the loop is chosen."""

    CPW = "cpw"
    GRADIENT = "gradient"
    ADJOINT = "adjoint"


@dataclass
class LoopParameters:
    """Controller parameters of the automatic loop.

    Parameters
    ----------
    tolerance : float
        Target relative trace error.
    theta : float, optional
        Safety factor of the stopping rule. Default ``0.8``.
    initial_cpw : float or str, optional
        Cells per wavelength of the first mesh, or ``"auto"`` for the initial
        CPW phase. Default ``"auto"``.
    cpw_start : float, optional
        First :math:`C` of the initial phase. Default ``2``.
    cpw_factor : float, optional
        Factor of :math:`C` between meshes of the initial phase. Default ``1.5``.
    cpw_max : float, optional
        Largest :math:`C` of the initial phase. Default ``6``.
    eta_reliable : float, optional
        Pilot considered reliable when :math:`\\eta` is at most this.
        Default ``0.3``.
    p0 : float, optional
        Initial rate, error :math:`\\sim N^{-p/2}`. Default ``1.8``.
    max_iterations : int, optional
        Maximum number of refinements. Default ``6``.
    growth_safety : float, optional
        Factor on the predicted budget growth. Default ``1.0``.
    growth_min : float, optional
        Smallest budget growth per iteration. Default ``1.15``.
    growth_max : float, optional
        Largest budget growth per iteration. Default ``4``.
    order : float, optional
        Convergence order :math:`q` of the size law. Default ``2.7``.
    smoothing : float or None, optional
        Gaussian smoothing length (km); ``None`` uses
        :math:`60\\,\\mathrm{m} \\times 7/f`. Default ``None``.
    grid_spacing : float, optional
        Spacing of the design grid (km). Default ``0.005``.
    cmax_ratio : float, optional
        Largest local refinement relative to the uniform-CPW mesh with the
        same budget. Default ``1.25``.
    dof_tolerance : float, optional
        Relative tolerance of the budget of an adaptive mesh. Default ``0.02``.
    seed : int, optional
        Mesh replica. Seed 0 uses the size fields as they are; a seed
        :math:`s > 0` multiplies every size field by the smooth random factor
        of :func:`femwavemesh.size_perturbation`, the same
        for every strategy, and is also gmsh's random seed. Default ``0``.
    size_perturbation : float, optional
        Standard deviation of that factor. Default ``0.03``.
    perturbation_correlation : float, optional
        Correlation length of that factor (km). Default ``0.1``.
    clamp_rate : bool, optional
        Clip an observed rate to :math:`[0.5, 6]`; ``False`` (the default)
        replaces a rate outside that range by ``p0``.
    order_candidates : tuple of float, optional
        Orders :math:`q` tried on the first adaptive refinement of the
        ``adjoint`` strategy: one mesh per candidate, each with a
        forward-only pilot, and the one with the smallest :math:`\\eta` is
        kept, its :math:`q` used from then on. Empty (the default) keeps
        ``order``. The v4 loop uses ``(2.7, 6, 14)``.
    correction_theta : float or None, optional
        When the accepted mesh :math:`M_{k+1}` has
        :math:`\\eta < \\theta_{corr}\\,\\mathrm{tol}` and :math:`M_k` was
        rejected, redo the step from :math:`M_k` with the rate measured
        between them, towards :math:`\\eta^* = c\\,\\theta\\,\\mathrm{tol}`
        (``c`` is ``correction_target``); that mesh replaces :math:`M_{k+1}`
        if its pilot accepts it. ``None`` (the default) never corrects; the
        v4 loop uses ``0.4``.
    correction_target : float, optional
        The factor ``c`` above. Default ``0.9``.
    max_dofs : int or None, optional
        Stop before building a mesh with more degrees of freedom than this
        (``"resource limit"``). ``None`` (the default) has no limit.
    floor_budget : str, optional
        Budget of the uniform-CPW mesh that sets the floor of an adaptive
        size: ``"target"`` (the default), the target of the new mesh, or
        ``"parent"``, the mesh it refines (the article's v4 code).
    cpw_dof_fit : bool, optional
        With ``True``, each CPW mesh built for a budget (the refinements and
        the correction of the ``cpw`` strategy) is fitted to ``dof_tolerance``
        of its target by :func:`fit_cpw_to_budget`, as in the article's v4
        code, and the loop continues from the fitted :math:`C`; the attempts
        are in the report's ``mesh_attempts``. ``False`` (the default) builds
        one mesh with :math:`C` scaled by the root of the growth. The meshes
        of the initial CPW phase have no budget and are never fitted.
    """

    tolerance: float
    theta: float = 0.8
    initial_cpw: float | str = "auto"
    cpw_start: float = 2.0
    cpw_factor: float = 1.5
    cpw_max: float = 6.0
    eta_reliable: float = 0.3
    p0: float = 1.8
    max_iterations: int = 6
    growth_safety: float = 1.0
    growth_min: float = 1.15
    growth_max: float = 4.0
    order: float = 2.7
    smoothing: float | None = None
    grid_spacing: float = 0.005
    cmax_ratio: float = 1.25
    dof_tolerance: float = 0.02
    seed: int = 0
    size_perturbation: float = 0.03
    perturbation_correlation: float = 0.1
    clamp_rate: bool = False
    order_candidates: tuple[float, ...] = field(default_factory=tuple)
    correction_theta: float | None = None
    correction_target: float = 0.9
    max_dofs: int | None = None
    floor_budget: str = "target"
    cpw_dof_fit: bool = False


class AutomaticMeshAdaptation:
    """Mesh loop to a trace-error tolerance with one of three strategies.

    Parameters
    ----------
    strategy : AdaptationStrategy or str
        ``"cpw"``, ``"gradient"`` or ``"adjoint"``.
    pilot : TwoLevelPilot
        Pilot used to estimate the error (and, for ``adjoint``, the indicator).
    velocity : VelocityGrid
        Velocity that sets the wavelength of the meshes (CPW and the floor of
        the adaptive sizes): :math:`v_p` for the acoustic wave, :math:`v_s`
        for the elastic one.
    domain : RectangularDomain
        Padded domain.
    frequency : float
        Peak frequency of the source (Hz).
    degree : int
        Degree of the KMV element (for the budgets).
    output_dir : str or pathlib.Path
        Directory of the meshes and of the report.
    parameters : LoopParameters
        Controller parameters.
    conforming_depths : sequence of float, optional
        Depths of horizontal interfaces imposed on every mesh.
    comm : mpi4py.MPI.Comm, optional
        Communicator of the pilots; meshes are built and the report written on
        its rank 0. Default ``firedrake.COMM_WORLD``.
    components : int, optional
        Components of the field (1 acoustic, the dimension for elastic),
        multiplying the degrees of freedom of the scalar space. Default ``1``.
    gradient_velocities : sequence of VelocityGrid, optional
        Velocities of the ``gradient`` strategy when there are several (the
        elastic :math:`v_p` and :math:`v_s`). Empty (the default) uses
        ``velocity`` alone, with the absolute gradient.
    """

    def __init__(self, strategy: AdaptationStrategy | str, pilot: TwoLevelPilot,
                 velocity: VelocityGrid, domain: RectangularDomain,
                 frequency: float, degree: int, output_dir: str | Path,
                 parameters: LoopParameters,
                 conforming_depths: Sequence[float] = (),
                 comm: MPI.Comm | None = None, components: int = 1,
                 gradient_velocities: Sequence[VelocityGrid] = ()) -> None:
        self._set_controller(
            strategy,
            pilot,
            frequency,
            degree,
            output_dir,
            parameters,
            comm,
            components,
            dimension=2,
        )
        self.velocity = velocity
        self.domain = domain
        self.conforming_depths = tuple(conforming_depths)
        self.z, self.x = domain.grid(parameters.grid_spacing)
        Z, X = np.meshgrid(self.z, self.x, indexing="ij")
        self.grid_velocity = velocity(Z, X)
        self.size_factor = size_perturbation(
            Z.shape, parameters.grid_spacing, parameters.seed,
            parameters.size_perturbation, parameters.perturbation_correlation)
        self.grid_gradient_velocities = [v(Z, X) for v in gradient_velocities]
        self.interior = domain.in_interior(Z, X)
        self.report = self._new_report(
            {"conforming_depths": list(self.conforming_depths)}
        )

    def _set_controller(
        self,
        strategy: AdaptationStrategy | str,
        pilot: TwoLevelPilot,
        frequency: float,
        degree: int,
        output_dir: str | Path,
        parameters: LoopParameters,
        comm: MPI.Comm | None,
        components: int,
        dimension: int,
    ) -> None:
        """Set the attributes the controller shares in 2D and 3D.

        Parameters
        ----------
        strategy : AdaptationStrategy or str
            Strategy of the loop.
        pilot : TwoLevelPilot
            Pilot of the meshes.
        frequency : float
            Peak frequency (Hz).
        degree : int
            Degree of the KMV element.
        output_dir : str or pathlib.Path
            Directory of the meshes and of the report.
        parameters : LoopParameters
            Controller parameters.
        comm : mpi4py.MPI.Comm or None
            Communicator of the pilots.
        components : int
            Components of the field.
        dimension : int
            Dimension of the meshes.

        Returns
        -------
        None
            The attributes are set in place.
        """
        self.strategy = AdaptationStrategy(strategy)
        self.pilot = pilot
        self.frequency = float(frequency)
        self.degree = int(degree)
        self.output_dir = Path(output_dir)
        self.parameters = parameters
        self.comm = fire.COMM_WORLD if comm is None else comm
        self.smoothing = (
            parameters.smoothing
            if parameters.smoothing is not None
            else 0.06 * 7.0 / self.frequency
        )
        self.components = int(components)
        self.dimension = int(dimension)
        # Forward-only pilots of the meshes built while choosing the order,
        # reused when the loop reaches the chosen one.
        self.pilot_cache: dict[str, PilotResult] = {}
        self.order_chosen = not parameters.order_candidates

    def _new_report(self, geometry: dict) -> dict:
        """Start the report of the loop.

        Parameters
        ----------
        geometry : dict
            Entries describing the interfaces the meshes conform to.

        Returns
        -------
        dict
            The report before any pilot.
        """
        return {
            "strategy": self.strategy.value,
            "parameters": asdict(self.parameters),
            "frequency_hz": self.frequency,
            "degree": self.degree,
            "smoothing_km": self.smoothing,
            **geometry,
            "initial_phase": [],
            "iterations": [],
        }

    # ------------------------------------------------------------ meshes
    def _on_root(self, build: Callable[[], T]) -> T:
        """Run ``build`` on rank 0 and broadcast its result.

        Parameters
        ----------
        build : callable
            Function without arguments.

        Returns
        -------
        T
            The broadcast result.
        """
        value = build() if self.comm.rank == 0 else None
        return self.comm.bcast(value, root=0)

    def _dofs(self, path: Path) -> int:
        """KMV degrees of freedom of a mesh file.

        Parameters
        ----------
        path : pathlib.Path
            Mesh file.

        Returns
        -------
        int
            Dimension of the KMV space of the field (scalar or vector).
        """
        _, triangles = read_triangulation(path)
        return self.components * count_kmv_dofs(triangles, self.degree)

    def cpw_mesh(self, cpw: float, precise_name: bool = False) -> tuple[Path, int]:
        """Build (or reuse) a uniform-CPW mesh.

        Parameters
        ----------
        cpw : float
            Cells per wavelength, :math:`h = v/(C f)` with :math:`v` the
            sizing velocity.
        precise_name : bool, optional
            Name the mesh by :math:`C` to 8 significant digits instead of 4,
            so that the close :math:`C` of a budget fit do not reuse each
            other's file. Default ``False``.

        Returns
        -------
        tuple
            Mesh path and its number of degrees of freedom.
        """
        name = f"{_cpw_name(cpw, precise_name)}_s{self.parameters.seed}"
        path = self.output_dir / "meshes" / f"{name}.msh"

        def build() -> tuple[Path, int]:
            """Generate the mesh unless it exists, and count its DOFs.

            Returns
            -------
            tuple
                Mesh path and its number of degrees of freedom.
            """
            if not path.exists():
                spacing = self.parameters.grid_spacing
                size = VelocityGrid(
                    cpw_size(
                        self.grid_velocity * self.size_factor, cpw, self.frequency
                    ),
                    self.z[0],
                    self.x[0],
                    spacing,
                    spacing,
                )
                generate_mesh(
                    path,
                    self.domain,
                    size,
                    self.conforming_depths,
                    seed=self.parameters.seed,
                )
            return path, self._dofs(path)

        return self._on_root(build)

    def fitted_cpw_mesh(self, guess: float, target: int) -> tuple[Path, int, float]:
        """Build the uniform-CPW mesh of a budget, fitting :math:`C` to it.

        Parameters
        ----------
        guess : float
            First cells per wavelength tried.
        target : int
            Target number of degrees of freedom.

        Returns
        -------
        tuple
            Path, degrees of freedom and cells per wavelength of the accepted
            mesh, within ``dof_tolerance`` of ``target`` (see
            :func:`fit_cpw_to_budget`). The attempts are recorded in the
            report's ``mesh_attempts`` under the accepted mesh's name.
        """
        meshes = []

        def build(cpw: float) -> int:
            """Build the mesh of a :math:`C` and count its DOFs.

            Parameters
            ----------
            cpw : float
                Cells per wavelength.

            Returns
            -------
            int
                Degrees of freedom of the mesh.
            """
            path, dofs = self.cpw_mesh(cpw, precise_name=True)
            meshes.append(path)
            return dofs

        cpw, dofs, trials = fit_cpw_to_budget(
            target, guess, build, self.parameters.dof_tolerance, self.dimension
        )
        self.report.setdefault("mesh_attempts", {})[meshes[-1].name] = {
            "target_dofs": target,
            "dofs": [t["dofs"] for t in trials],
            "cpw": [t["cpw"] for t in trials],
            "meshes": [m.name for m in meshes],
        }
        return meshes[-1], dofs, cpw

    def adaptive_mesh(self, name: str, density: np.ndarray, current: Path,
                      target: int, equivalent_cpw: float) -> tuple[Path, int]:
        """Build a mesh by the adaptive law with a given budget.

        Parameters
        ----------
        name : str
            Mesh name.
        density : numpy.ndarray
            Refinement density on the design grid.
        current : pathlib.Path
            Current mesh, whose local size caps the new one.
        target : int
            Target number of degrees of freedom.
        equivalent_cpw : float
            Cells per wavelength of a uniform mesh with that budget.

        Returns
        -------
        tuple
            Mesh path and its number of degrees of freedom.
        """
        path = self.output_dir / "meshes" / f"{name}.msh"
        p = self.parameters

        def build() -> tuple[Path, int]:
            """Generate the mesh, rescaling until it meets the budget.

            Returns
            -------
            tuple
                Mesh path and its number of degrees of freedom.
            """
            points, triangles = read_triangulation(current)
            current_size = local_mesh_size(points, triangles, self.z, self.x)
            field = AdaptiveSizeField(density, current_size, self.z, self.x, p.order)
            field.set_floor(self.grid_velocity, self.frequency, equivalent_cpw,
                            p.cmax_ratio)
            # DOFs per unit of sum(h^-2) area, measured on the current mesh.
            calibration = dof_calibration(
                self.components * count_kmv_dofs(triangles, self.degree),
                current_size,
                p.grid_spacing,
            )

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
                generate_mesh(
                    path,
                    self.domain,
                    law.grid.scaled(self.size_factor),
                    self.conforming_depths,
                    seed=p.seed,
                )
                return self._dofs(path)

            return path, fit_to_budget(
                field, target, calibration, mesh, p.dof_tolerance
            )

        return self._on_root(build)

    # ------------------------------------------------------------ pilots
    @staticmethod
    def _work(result: PilotResult) -> dict:
        """Cost of a pilot in DOF-steps and wall time.

        Parameters
        ----------
        result : PilotResult
            The pilot.

        Returns
        -------
        dict
            Work and wall time of the forwards and of the adjoints. Shots
            propagated twice (see :meth:`TwoLevelPilot.run`) count twice.
        """
        runs = len(result.trace_errors) + len(result.repeated_shots)
        seconds = np.array(list(result.seconds.values()))
        return {
            "work_forwards": (result.dofs_coarse + result.dofs_fine) * result.steps * runs,
            "work_adjoint": result.dofs_fine * result.steps * len(result.adjoint_shots),
            "wall_forwards_s": float(seconds[:, :2].sum()),
            "wall_adjoint_s": float(seconds[:, 2].sum()),
        }

    def _write(self) -> None:
        """Write the report on rank 0.

        Returns
        -------
        None
            ``report.json`` is written in the output directory.
        """
        if self.comm.rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"report_{self.strategy.value}.json"
            path.write_text(json.dumps(self.report, indent=1, default=str))

    # ------------------------------------------------------------ loop
    def initial_mesh(self) -> tuple[Path, int, float, PilotResult | None]:
        """First mesh of the loop, from a fixed CPW or the initial CPW phase.

        Returns
        -------
        tuple
            Mesh path, its degrees of freedom, its cells per wavelength and the
            forward-only pilot of that mesh from the initial phase (``None``
            with a fixed initial CPW, where no pilot has run yet).
        """
        p = self.parameters
        if str(p.initial_cpw).lower() != "auto":
            cpw = float(p.initial_cpw)
            path, dofs = self.cpw_mesh(cpw)
            return path, dofs, cpw, None
        cpw = p.cpw_start
        while True:
            path, dofs = self.cpw_mesh(cpw)
            result = self.pilot.run(str(path))
            eta = result.worst_trace_error
            record = {"cpw": cpw, "mesh": path.name, "dofs": dofs,
                      "eta_per_shot": result.trace_errors, "eta_worst": eta,
                      **self._work(result)}
            if eta <= p.theta * p.tolerance:
                record["decision"] = "tolerance already met"
            elif eta > p.eta_reliable and cpw * p.cpw_factor <= p.cpw_max + 1e-9:
                record["decision"] = "pilot not reliable: raise C"
            elif eta > p.eta_reliable:
                record["decision"] = "cpw_max reached"
            else:
                record["decision"] = "pilot reliable: start refining"
            self.report["initial_phase"].append(record)
            self._write()
            if record["decision"] != "pilot not reliable: raise C":
                return path, dofs, cpw, result
            cpw *= p.cpw_factor

    def run(self) -> dict:
        """Run the loop until the tolerance or the iteration limit.

        Returns
        -------
        dict
            The report, also written to ``report_<strategy>.json``.
        """
        p = self.parameters
        d = self.dimension
        start = time.perf_counter()
        mesh, dofs, cpw0, initial_result = self.initial_mesh()
        self.report["initial_cpw_effective"] = cpw0
        dofs0, cpw = dofs, cpw0
        history = []
        # The meshes of the loop with what a correction refinement needs.
        visited = []
        adjoint = self.strategy is AdaptationStrategy.ADJOINT
        threshold = p.theta * p.tolerance
        reused_initial = False
        for k in range(p.max_iterations + 1):
            # The indicator only serves to build the next mesh: not needed on
            # the last allowed iteration, and skipped by the pilot when the
            # mesh turns out to be accepted.
            need_indicator = adjoint and k < p.max_iterations
            reused = False
            if k == 0 and initial_result is not None and (
                    not need_indicator
                    or initial_result.worst_trace_error <= threshold):
                # The initial phase already ran this forward-only pilot.
                result = initial_result
                reused_initial = True
            else:
                result, reused = self._pilot(mesh, need_indicator, threshold)
            eta = result.worst_trace_error
            history.append((dofs, eta))
            visited.append(
                {"mesh": mesh, "dofs": dofs, "eta": eta, "cpw": cpw, "density": None}
            )
            rate = self._rate(history)
            accept = eta <= threshold
            iteration = {
                "k": k, "mesh": mesh.name, "dofs": dofs,
                "cpw_equivalent": cpw0 * _root(dofs / dofs0, d),
                "eta_per_shot": result.trace_errors, "eta_worst": eta,
                "steps": result.steps, "dt": result.dt, "rate_used": rate,
                "pilot_reused": (k == 0 and reused_initial) or reused,
                "adjoint_shots": list(result.adjoint_shots),
                "repeated_shots": list(result.repeated_shots),
                "identity_ratios": result.identity_ratios,
                **self._work(result),
                **(
                    {"checkpointing": result.checkpointing}
                    if result.checkpointing
                    else {}
                ),
                "decision": ("accept" if accept else
                             "iteration limit" if k == p.max_iterations else "refine"),
            }
            self.report["iterations"].append(iteration)
            self._write()
            if accept or k == p.max_iterations:
                break

            growth = min(
                max(p.growth_safety * (eta / threshold) ** (d / rate), p.growth_min),
                p.growth_max,
            )
            target = int(dofs * growth)
            if p.max_dofs is not None and target > p.max_dofs:
                iteration["decision"] = "resource limit"
                iteration["next"] = {"growth": growth, "target_dofs": target}
                self._write()
                break
            if self.strategy is AdaptationStrategy.CPW and p.cpw_dof_fit:
                mesh, dofs, cpw = self.fitted_cpw_mesh(
                    cpw * _root(target / dofs, d), target
                )
            elif self.strategy is AdaptationStrategy.CPW:
                cpw *= _root(growth, d)
                mesh, dofs = self.cpw_mesh(cpw)
            else:
                density = self.density(result)
                visited[-1]["density"] = density
                name = f"{self.strategy.value}_it{k + 1}_s{p.seed}"
                mesh, dofs = self._refine(
                    name,
                    density,
                    mesh,
                    target,
                    self._equivalent_cpw(cpw0, dofs0, target, dofs),
                )
            iteration["next"] = {"growth": growth, "target_dofs": target,
                                 "obtained_dofs": dofs, "mesh": mesh.name}
            if self.strategy is AdaptationStrategy.CPW and p.cpw_dof_fit:
                iteration["next"]["cpw"] = cpw
            self._write()

        final = self.report["iterations"][-1]
        self.report["accepted"] = final["decision"] == "accept"
        if p.correction_theta is not None:
            correction = None
            if self.report["accepted"]:
                correction = self._correction(visited, threshold, cpw0, dofs0)
            else:
                self.report["correction"] = {
                    "triggered": False,
                    "reason": "the loop did not accept",
                }
            if correction is not None:
                mesh, dofs, eta = correction
            else:
                eta = final["eta_worst"]
            self.report["accepted_dofs"] = dofs
            self.report["accepted_eta"] = eta
        self.report["accepted_mesh"] = str(mesh)
        phase = self.report["initial_phase"]
        # The pilot of the last mesh of the initial phase is counted once: in
        # iteration 0 when that iteration reused it, in the phase otherwise.
        counted = phase[:-1] if reused_initial else phase
        iterations = self.report["iterations"]
        self.report["search_cost"] = {
            "work": sum(i["work_forwards"] + i["work_adjoint"] for i in iterations)
            + sum(r["work_forwards"] for r in counted),
            "wall_s": sum(i["wall_forwards_s"] + i["wall_adjoint_s"] for i in iterations)
            + sum(r["wall_forwards_s"] for r in counted),
            "iterations": len(iterations),
            "initial_phase_pilots": len(counted),
        }
        # Pilots outside the iterations: the order candidates (except one an
        # iteration reused, counted there) and the correction.
        extra = [
            c
            for c in self.report.get("order_selection", {}).get("candidates", [])
            if not c["reused"]
        ]
        extra += (
            [self.report["correction"]]
            if self.report.get("correction", {}).get("triggered")
            else []
        )
        if extra:
            cost = self.report["search_cost"]
            cost["work"] += sum(e["work_forwards"] + e["work_adjoint"] for e in extra)
            cost["wall_s"] += sum(
                e["wall_forwards_s"] + e["wall_adjoint_s"] for e in extra
            )
            cost["extra_pilots"] = len(extra)
        self.report["elapsed_s"] = time.perf_counter() - start
        self._write()
        return self.report

    def _rate(self, history: list[tuple[int, float]]) -> float:
        r"""Convergence rate used for the next budget.

        Parameters
        ----------
        history : list of tuple
            Degrees of freedom and :math:`\eta` of each mesh of the loop.

        Returns
        -------
        float
            The rate :math:`p` measured between the last two meshes when
            :math:`\eta` decreased, clipped to :math:`[0.5, 6]` (with
            ``clamp_rate``) or replaced by ``p0`` outside it; ``p0``
            otherwise.
        """
        p = self.parameters
        rate = p.p0
        if len(history) >= 2 and history[-1][1] < history[-2][1]:
            observed = (
                self.dimension
                * math.log(history[-2][1] / history[-1][1])
                / math.log(history[-1][0] / history[-2][0])
            )
            if p.clamp_rate:
                if math.isfinite(observed) and observed > 0:
                    rate = min(max(observed, 0.5), 6.0)
            elif 0.5 <= observed <= 6.0:
                rate = observed
        return rate

    def _equivalent_cpw(
        self, cpw0: float, dofs0: int, target: int, parent: int
    ) -> float:
        """Cells per wavelength of the uniform mesh that sets the floor.

        Parameters
        ----------
        cpw0 : float
            Cells per wavelength of the first mesh of the loop.
        dofs0 : int
            Its degrees of freedom.
        target : int
            Budget of the new mesh.
        parent : int
            Degrees of freedom of the mesh it refines.

        Returns
        -------
        float
            :math:`C_0 (N/N_0)^{1/d}`, with :math:`N` the target or the
            parent's budget (``floor_budget``).
        """
        budget = target if self.parameters.floor_budget == "target" else parent
        return cpw0 * _root(budget / dofs0, self.dimension)

    def _pilot(
        self, mesh: Path, need_indicator: bool, threshold: float
    ) -> tuple[PilotResult, bool]:
        r"""Pilot of a mesh of the loop, reusing one already run if it serves.

        Parameters
        ----------
        mesh : pathlib.Path
            The mesh.
        need_indicator : bool
            The indicator is needed unless the mesh is accepted.
        threshold : float
            :math:`\theta\,\mathrm{tol}`.

        Returns
        -------
        tuple
            The pilot and whether it was a forward-only pilot run while
            choosing the order.
        """
        cached = self.pilot_cache.pop(str(mesh), None)
        if cached is not None and (
            not need_indicator or cached.worst_trace_error <= threshold
        ):
            self._mark_reused(mesh)
            return cached, True
        return (
            self.pilot.run(
                str(mesh),
                compute_indicator=need_indicator,
                skip_indicator_below=threshold if need_indicator else None,
            ),
            False,
        )

    def _mark_reused(self, mesh: Path) -> None:
        """Record that an iteration reused the pilot of an order candidate.

        Parameters
        ----------
        mesh : pathlib.Path
            The candidate mesh.

        Returns
        -------
        None
            Its entry in the report is marked.
        """
        for candidate in self.report["order_selection"]["candidates"]:
            if candidate["mesh"] == Path(mesh).name:
                candidate["reused"] = True

    def density(self, result: PilotResult) -> np.ndarray:
        """Refinement density of the next adaptive mesh.

        Parameters
        ----------
        result : PilotResult
            Pilot of the current mesh, with its indicator for ``adjoint``.

        Returns
        -------
        numpy.ndarray
            The density on the design grid, on every process.
        """
        p = self.parameters
        if self.strategy is AdaptationStrategy.ADJOINT:
            return self._on_root(
                lambda: adjoint_density(
                    result.centroids,
                    result.indicators,
                    np.array(
                        [
                            result.trace_errors[s] ** 2
                            for s in sorted(result.trace_errors)
                        ]
                    ),
                    self.z,
                    self.x,
                    self.smoothing,
                )
            )
        if self.grid_gradient_velocities:
            # Relative gradients, so that each velocity weighs alike.
            return sum(
                gradient_density(
                    np.log(v), p.grid_spacing, self.smoothing, self.interior
                )
                for v in self.grid_gradient_velocities
            )
        return gradient_density(
            self.grid_velocity, p.grid_spacing, self.smoothing, self.interior
        )

    def _refine(
        self,
        name: str,
        density: np.ndarray,
        current: Path,
        target: int,
        equivalent_cpw: float,
    ) -> tuple[Path, int]:
        """Build the next adaptive mesh, choosing the order the first time.

        Parameters
        ----------
        name : str
            Mesh name.
        density : numpy.ndarray
            Refinement density on the design grid.
        current : pathlib.Path
            Current mesh.
        target : int
            Target number of degrees of freedom.
        equivalent_cpw : float
            Cells per wavelength of the uniform mesh that sets the floor.

        Returns
        -------
        tuple
            Mesh path and its number of degrees of freedom.
        """
        if self.order_chosen or self.strategy is not AdaptationStrategy.ADJOINT:
            return self.adaptive_mesh(name, density, current, target, equivalent_cpw)
        base = self.parameters
        selection = {
            "current_mesh": Path(current).name,
            "target_dofs": target,
            "candidates": [],
        }
        self.report["order_selection"] = selection
        best = None
        for order in base.order_candidates:
            self.parameters = replace(base, order=order)
            path, dofs = self.adaptive_mesh(
                f"{name}_q{order:g}".replace(".", "p"),
                density,
                current,
                target,
                equivalent_cpw,
            )
            result = self.pilot.run(str(path))
            eta = result.worst_trace_error
            selection["candidates"].append(
                {
                    "order": order,
                    "mesh": path.name,
                    "dofs": dofs,
                    "eta_per_shot": result.trace_errors,
                    "eta_worst": eta,
                    "reused": False,
                    **self._work(result),
                }
            )
            self._write()
            if best is None or eta < best[2]:
                best = (order, path, eta, dofs, result)
        order, path, _, dofs, result = best
        self.parameters = replace(base, order=order)
        self.order_chosen = True
        # Only the chosen mesh is visited again.
        self.pilot_cache[str(path)] = result
        selection["order"] = order
        self._write()
        return path, dofs

    def _correction(
        self, visited: list[dict], threshold: float, cpw0: float, dofs0: int
    ) -> tuple[Path, int, float] | None:
        r"""Correction refinement of the last step of an accepted loop.

        Parameters
        ----------
        visited : list of dict
            Mesh, degrees of freedom, :math:`\eta`, cells per wavelength and
            density (of the next step) of each mesh of the loop.
        threshold : float
            :math:`\theta\,\mathrm{tol}`.
        cpw0 : float
            Cells per wavelength of the first mesh of the loop.
        dofs0 : int
            Its degrees of freedom.

        Returns
        -------
        tuple or None
            Mesh, degrees of freedom and :math:`\eta` of the correction when
            its pilot accepts it; ``None`` otherwise (see the report's
            ``correction``).
        """
        p = self.parameters
        d = self.dimension
        block = {"triggered": False}
        self.report["correction"] = block
        if len(visited) < 2:
            block["reason"] = "no refinement step"
            return None
        previous, last = visited[-2], visited[-1]
        if last["eta"] >= p.correction_theta * p.tolerance:
            block["reason"] = "accepted error at or above theta_corr tol"
            return None
        rate = (
            d
            * math.log(previous["eta"] / last["eta"])
            / math.log(last["dofs"] / previous["dofs"])
        )
        rate = min(max(rate, 0.5), 6.0)
        goal = p.correction_target * threshold
        target = previous["dofs"] * (previous["eta"] / goal) ** (d / rate)
        block.update(
            {
                "eta_k": previous["eta"],
                "dofs_k": previous["dofs"],
                "eta_k1": last["eta"],
                "dofs_k1": last["dofs"],
                "rate": rate,
                "eta_goal": goal,
                "target_dofs": target,
            }
        )
        if target >= 0.95 * last["dofs"]:
            block["reason"] = "target at or above 0.95 of the accepted mesh"
            return None
        if self.strategy is AdaptationStrategy.CPW:
            cpw = previous["cpw"] * _root(target / previous["dofs"], d)
            if p.cpw_dof_fit:
                mesh, dofs, cpw = self.fitted_cpw_mesh(cpw, int(target))
            else:
                mesh, dofs = self.cpw_mesh(cpw)
            block["cpw"] = cpw
        else:
            name = f"{self.strategy.value}_it{len(visited) - 1}_corr_s{p.seed}"
            mesh, dofs = self.adaptive_mesh(
                name,
                previous["density"],
                previous["mesh"],
                int(target),
                self._equivalent_cpw(cpw0, dofs0, int(target), previous["dofs"]),
            )
            block["order"] = float(p.order)
        result = self.pilot.run(str(mesh))
        eta = result.worst_trace_error
        accepted = eta <= threshold
        block.update(
            {
                "triggered": True,
                "mesh": mesh.name,
                "dofs": dofs,
                "eta": eta,
                "eta_per_shot": result.trace_errors,
                "decision": "accept" if accepted else "keep the loop's mesh",
                **self._work(result),
            }
        )
        self._write()
        return (mesh, dofs, eta) if accepted else None


class AutomaticMeshAdaptation3D(AutomaticMeshAdaptation):
    r"""The mesh loop on tetrahedral meshes of a padded box.

    The controller is that of :class:`AutomaticMeshAdaptation` with
    :math:`d = 3`; the meshes come from :func:`femwavemesh.generate_mesh_3d`,
    in femwavemesh's ``(x, y, z)`` (the pilot reads them in spyro's
    ``(z, x, y)``, see :mod:`spyro.adaptivity.axes`), split by a faceted sea
    floor when one is given (marker 7). The design grid is the grid of the
    model; the ``grid_spacing``, ``seed`` and size-perturbation parameters of
    the loop are not used.

    ``cpw``
        :class:`femwavemesh.CPWSize`, :math:`h = v/(C f)` at each point.
    ``adjoint``
        :class:`femwavemesh.SizeLaw` in 3D on the grid, from the size the
        mesh it refines asked for (:math:`v/(C f)` for a CPW mesh, the law's
        size for an adaptive one: no local size is measured on tetrahedra),
        with the floor :math:`v/(c_{\max} C_{eq} f)`, handed to gmsh by
        :class:`femwavemesh.ScatteredSize` at the grid points and rescaled
        to ``dof_tolerance`` of the target: each mesh recalibrates the DOFs
        per unit of :math:`\int h^{-3}` before the next scale is asked of the
        law (:func:`femwavemesh.fit_to_budget` one attempt at a time; its own
        rescaling by :math:`(N/N_{target})^{1/3}` converges slowly when the
        floor and ceiling clip the size). The attempts are in the report's
        ``mesh_attempts``. The density is the campaign's
        (:func:`~spyro.adaptivity.size_fields.volume_density`, the default)
        or the 2D rule (:func:`~spyro.adaptivity.size_fields.adjoint_density`
        on a ``(z, x, y)`` grid), see ``density``.

    Parameters
    ----------
    strategy : AdaptationStrategy or str
        ``"cpw"`` or ``"adjoint"``.
    pilot : TwoLevelPilot
        Pilot of the meshes, with a 3D dictionary.
    velocity : femwavemesh.VelocityGrid3D
        Velocity that sets the wavelength of the meshes, in ``(x, y, z)``;
        with a sea floor, its ``fixed_layer`` holds the water above it.
    domain : femwavemesh.BoxDomain
        Padded box.
    frequency : float
        Peak frequency of the source (Hz).
    degree : int
        Degree of the KMV element (for the budgets).
    output_dir : str or pathlib.Path
        Directory of the meshes and of the report.
    parameters : LoopParameters
        Controller parameters.
    seafloor : femwavemesh.FacetedSurface, optional
        Sea floor imposed on every mesh. ``None`` (the default) meshes the
        box alone.
    density : str, optional
        ``"volume"`` (the default): the article's 3D campaign, the sum over
        the shots of :math:`|\eta_K|/|K|`, without weights.
        ``"weighted"``: the 2D rule, each shot normalised and weighted by its
        squared trace error, per unit volume.
    comm : mpi4py.MPI.Comm, optional
        Communicator of the pilots; meshes are built and the report written
        on its rank 0. Default ``firedrake.COMM_WORLD``.

    Raises
    ------
    NotImplementedError
        For the ``gradient`` strategy.
    ValueError
        For an unknown density.
    """

    def __init__(
        self,
        strategy: AdaptationStrategy | str,
        pilot: TwoLevelPilot,
        velocity: VelocityGrid3D,
        domain: BoxDomain,
        frequency: float,
        degree: int,
        output_dir: str | Path,
        parameters: LoopParameters,
        seafloor: FacetedSurface | None = None,
        density: str = "volume",
        comm: MPI.Comm | None = None,
    ) -> None:
        if AdaptationStrategy(strategy) is AdaptationStrategy.GRADIENT:
            raise NotImplementedError("The 3D loop has the cpw and adjoint strategies.")
        if density not in ("volume", "weighted"):
            raise ValueError(f"Unknown density {density!r}: 'volume' or 'weighted'.")
        self._set_controller(
            strategy,
            pilot,
            frequency,
            degree,
            output_dir,
            parameters,
            comm,
            components=1,
            dimension=3,
        )
        self.velocity = velocity
        self.domain = domain
        self.seafloor = seafloor
        self.density_rule = density
        # Grid points (x, y, z), depth slowest, and the velocity there.
        self.points, self.grid_velocity = velocity.on_grid()
        self.spacing = velocity.spacing
        # Size each mesh asked for, on the grid (rank 0): the h_k of the law
        # of the mesh that refines it.
        self.requested_size: dict[str, np.ndarray] = {}
        self.report = self._new_report(
            {
                "seafloor": seafloor is not None,
                "density": density,
                "design_grid_km": self.spacing,
            }
        )

    def _dofs(self, path: Path) -> int:
        """KMV degrees of freedom of a tetrahedral mesh file.

        Parameters
        ----------
        path : pathlib.Path
            Mesh file.

        Returns
        -------
        int
            Dimension of the scalar KMV space.
        """
        _, tetrahedra = read_tetrahedra(path)
        return count_kmv_dofs(tetrahedra, self.degree)

    def cpw_mesh(self, cpw: float, precise_name: bool = False) -> tuple[Path, int]:
        """Build (or reuse) a uniform-CPW tetrahedral mesh.

        Parameters
        ----------
        cpw : float
            Cells per wavelength, :math:`h = v/(C f)` at each point.
        precise_name : bool, optional
            Name the mesh by :math:`C` to 8 significant digits instead of 4,
            so that the close :math:`C` of a budget fit do not reuse each
            other's file. Default ``False``.

        Returns
        -------
        tuple
            Mesh path and its number of degrees of freedom.
        """
        name = _cpw_name(cpw, precise_name)
        path = self.output_dir / "meshes" / f"{name}.msh"

        def build() -> tuple[Path, int]:
            """Generate the mesh unless it exists, and count its DOFs.

            Returns
            -------
            tuple
                Mesh path and its number of degrees of freedom.
            """
            if not path.exists():
                generate_mesh_3d(
                    path,
                    self.domain,
                    CPWSize(self.velocity, cpw, self.frequency),
                    self.seafloor,
                )
            self.requested_size[str(path)] = cpw_size(
                self.grid_velocity, cpw, self.frequency
            )
            return path, self._dofs(path)

        return self._on_root(build)

    def adaptive_mesh(
        self,
        name: str,
        density: np.ndarray,
        current: Path,
        target: int,
        equivalent_cpw: float,
    ) -> tuple[Path, int]:
        """Build a tetrahedral mesh by the adaptive law with a given budget.

        Parameters
        ----------
        name : str
            Mesh name.
        density : numpy.ndarray
            Refinement density on the grid of the model.
        current : pathlib.Path
            Mesh it refines, whose requested size caps the new one.
        target : int
            Target number of degrees of freedom.
        equivalent_cpw : float
            Cells per wavelength of the uniform mesh that sets the floor.

        Returns
        -------
        tuple
            Mesh path and its number of degrees of freedom.
        """
        path = self.output_dir / "meshes" / f"{name}.msh"
        p = self.parameters

        def build() -> tuple[Path, int]:
            """Generate the mesh, rescaling until it meets the budget.

            Returns
            -------
            tuple
                Mesh path and its number of degrees of freedom.
            """
            current_size = self.requested_size[str(current)]
            law = SizeLaw(density, current_size, self.spacing, p.order)
            law.set_floor(
                self.grid_velocity, self.frequency, equivalent_cpw, p.cmax_ratio
            )
            # DOFs per unit of sum(h^-3) volume, from the mesh it refines.
            calibration = dof_calibration(
                self._dofs(current), current_size, self.spacing
            )

            def mesh(law: SizeLaw) -> int:
                """Generate the mesh of the law and count its DOFs.

                Parameters
                ----------
                law : femwavemesh.SizeLaw
                    The law at the scale being tried.

                Returns
                -------
                int
                    Degrees of freedom of the mesh.
                """
                generate_mesh_3d(
                    path,
                    self.domain,
                    ScatteredSize(self.points, law.h.ravel()),
                    self.seafloor,
                )
                return self._dofs(path)

            attempts = []
            for _ in range(BUDGET_ATTEMPTS_3D):
                dofs = fit_to_budget(
                    law, target, calibration, mesh, p.dof_tolerance, attempts=1
                )
                attempts.append(dofs)
                if abs(dofs / target - 1.0) <= p.dof_tolerance:
                    break
                # The clip makes the DOFs respond to the scale less than as
                # its cube: recalibrate on this mesh and ask the law again.
                calibration = dofs / float((law.h**-3.0).sum() * self.spacing**3)
            self.report.setdefault("mesh_attempts", {})[path.name] = {
                "target_dofs": target,
                "dofs": attempts,
            }
            self.requested_size[str(path)] = law.h.copy()
            return path, dofs

        return self._on_root(build)

    def density(self, result: PilotResult) -> np.ndarray:
        """Refinement density of the next adaptive mesh, on the model's grid.

        Parameters
        ----------
        result : PilotResult
            Pilot of the current mesh, with its indicator, centroids and
            volumes.

        Returns
        -------
        numpy.ndarray
            The density, shape of the model's grid ``(depth, y, x)``, on
            every process.
        """

        def build() -> np.ndarray:
            """Compute the density on rank 0, which holds the indicator.

            Returns
            -------
            numpy.ndarray
                The density.
            """
            if self.density_rule == "volume":
                return volume_density(
                    to_femwavemesh_axes(result.centroids),
                    result.volumes,
                    result.indicators,
                    self.points,
                    self.grid_velocity.shape,
                    self.spacing,
                    self.smoothing,
                )
            # The 2D rule on spyro's (z, x, y) grid, then in the order of the
            # model's grid: depth (increasing downwards), y, x.
            weights = np.array(
                [result.trace_errors[s] ** 2 for s in sorted(result.trace_errors)]
            )
            z = -self.velocity.depth[::-1]
            rho = adjoint_density(
                result.centroids,
                result.indicators,
                weights,
                z,
                self.velocity.x,
                self.smoothing,
                y=self.velocity.y,
            )
            return np.transpose(rho, (0, 2, 1))[::-1]

        return self._on_root(build)
