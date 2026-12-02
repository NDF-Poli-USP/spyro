"""Automatic mesh loop on a Marmousi2 window: CPW, velocity gradient or adjoint.

The user gives only the tolerance on the relative trace error; the loop
builds a sequence of meshes until the two-level pilot estimate of the worst
shot falls below ``theta * tol``. The three strategies share the pilot, the
estimate and the stopping rule; they differ in how the next mesh is chosen
(see :mod:`spyro.adaptivity.automatic_loop`). The adjoint strategy obtains
its indicator from spyro's implemented adjoint.

Default case (same window and acquisition as the KMV4 calibration study):
KMV4 triangles, 7 Hz Ricker, 2 s, a 2 km x 1.6 km window of Marmousi2 with
0.3 km of absorbing pad at the bottom and sides, three sources at 50 m depth
and 101 receivers at 100 m depth. The trace error is measured after the sea
floor reflection (window of the calibration study).

The velocity is read from an ``.npz`` file with ``vp`` (km/s, indexed
``[ix, idepth]``), ``x_origin`` and ``h`` (km), as written by the calibration
study. Values outside the file are extended from its edges.

Elastic case (``--wave elastic``): spyro's isotropic elastic solver, with
:math:`v_p` and :math:`v_s` as the material parameters (density fixed), on
a land window without the water layer. The ``.npz`` then also holds ``vs``
(km/s) and ``rho`` (g/cm^3), its depth axis starts at the sea floor, now the
traction-free top, and ``z_top_km`` gives the depth of that top in
Marmousi2. The sources are vertical point forces, the traces are both
displacement components and the error uses the full traces. The bottom and
sides carry spyro's local elastic condition (``--abc``, Stacey by default);
the meshes are sized by :math:`v_s` and the gradient strategy uses the
relative gradients of :math:`v_p` and :math:`v_s`.

Usage::

    mpiexec -n 4 python marmousi_automatic_loop.py --model marmousi_window.npz \\
        --strategy adjoint --tol 0.05 --output results/adjoint_tol0p05

Outputs ``report_<strategy>.json`` and the meshes in ``--output``. Positions
in the meshes and reports are local: ``x`` is measured from the left end of
the pad (8.7 km of Marmousi2 by default), because spyro requires
``0 <= x <= length_x``.

Notes
-----
The top is a pressure-free surface (``u = 0``, ``free_surface: True``), as in
the calibration study; ``--rigid-top`` uses the natural (Neumann) condition
instead. The bottom and sides carry spyro's first-order non-reflecting
conditions (``abc_type: "nrbc"``). ``--damping-reflection 1e-3`` adds the
calibration study's quadratic damping layer in the pad; without it absolute
errors are not directly comparable between the two codes, while the
comparison between strategies is.

AI assistance: implementation by Claude (Anthropic), reviewed by the author.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import numpy as np

from femwavemesh import RectangularDomain, VelocityGrid

from spyro.mpi.spyro_mpi import SpyroEnsemble
from spyro.adaptivity import TwoLevelPilot
from spyro.adaptivity.automatic_loop import (AutomaticMeshAdaptation,
                                             LoopParameters)


def add_problem_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of the model, acquisition, boundaries and pilot.

    Shared by this loop and by ``validate_against_reference.py``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser that receives the options.
    """
    parser.add_argument("--model", required=True, help="velocity window (.npz)")
    parser.add_argument("--wave", choices=["acoustic", "elastic"], default="acoustic")
    parser.add_argument("--abc", choices=["Stacey", "CE_A1", "none"], default="Stacey",
                        help="local absorbing condition of the elastic wave on the "
                             "bottom and sides; 'none' leaves them traction free, "
                             "so the damping layer alone absorbs (needs "
                             "--damping-reflection)")
    parser.add_argument("--frequency", type=float, default=7.0, help="Hz")
    parser.add_argument("--final-time", type=float, default=2.0, help="s")
    parser.add_argument("--degree", type=int, default=4, help="KMV degree")
    parser.add_argument("--pad", type=float, default=0.3, help="km")
    parser.add_argument("--x-range", type=float, nargs=2, default=(9.0, 11.0))
    parser.add_argument("--depth", type=float, default=None,
                        help="km, below the top; default 1.6 km below the sea "
                             "surface (acoustic) or the sea floor (elastic)")
    parser.add_argument("--conforming-depths", type=float, nargs="*", default=None,
                        help="horizontal interfaces (z, km); default the sea floor "
                             "(acoustic) or none (elastic)")
    parser.add_argument("--water-depth", type=float, default=0.46,
                        help="km, for the post-sea-floor window (acoustic)")
    parser.add_argument("--window-delay", type=float, default=0.12,
                        help="s after the sea-floor reflection; negative for full "
                             "traces (acoustic; the elastic error uses full traces)")
    parser.add_argument("--dt-fraction", type=float, default=0.5)
    parser.add_argument("--accumulate-every", type=int, default=1)
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="hide the progress bar of the adjoint propagations",
    )
    parser.add_argument(
        "--damping-reflection",
        type=float,
        default=None,
        help="add a quadratic damping layer of the pad's thickness "
        "with this theoretical reflection (e.g. 1e-3, as in the "
        "calibration study); default none",
    )
    parser.add_argument(
        "--rigid-top",
        action="store_true",
        help="natural (Neumann) top instead of the pressure-free surface",
    )
    parser.add_argument(
        "--sea-floor-step",
        action="store_true",
        help="acoustic only: in the propagation (pilot, estimate, "
        "validation) the water is a fixed layer above the first "
        "conforming depth, so the sea floor is an exact step "
        "instead of the ramp of the bilinear grid; the mesh "
        "design keeps the original grid",
    )
    parser.add_argument(
        "--discontinuous-velocity",
        action="store_true",
        help="sample the material element by element "
        "(broken KMV space), as the FWI does; with "
        "--sea-floor-step each side of the sea floor keeps its value",
    )


def parse_arguments() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_problem_arguments(parser)
    parser.add_argument("--strategy", choices=["cpw", "gradient", "adjoint"],
                        required=True)
    parser.add_argument("--tol", type=float, required=True,
                        help="relative trace-error tolerance, e.g. 0.05")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--initial-cpw", default="auto")
    parser.add_argument("--cpw-start", type=float, default=2.0,
                        help="first C of the initial CPW phase (C per wavelength of "
                             "the sizing velocity: vp acoustic, vs elastic)")
    parser.add_argument("--cpw-factor", type=float, default=1.5,
                        help="factor of C between meshes of the initial phase")
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--eta-reliable", type=float, default=0.3,
                        help="initial CPW phase stops when the pilot error is below this")
    parser.add_argument("--p0", type=float, default=1.8,
                        help="initial convergence rate p (error ~ N^(-p/2)), used "
                             "until two iterations give a measured rate")
    parser.add_argument("--growth-min", type=float, default=1.15)
    parser.add_argument("--growth-max", type=float, default=4.0,
                        help="largest DOF growth per iteration")
    parser.add_argument("--growth-safety", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


@dataclass
class MarmousiProblem:
    """Pilot, velocity, domain and trace window of the Marmousi2 case.

    Attributes
    ----------
    pilot : TwoLevelPilot
        Two-level pilot with the acquisition and boundaries.
    velocity : VelocityGrid
        Velocity that sizes the meshes, in local ``(z, x)`` positions:
        :math:`v_p` (acoustic) or :math:`v_s` (elastic).
    domain : RectangularDomain
        Mesh domain, pad included.
    window : callable
        ``window(times, shot)``: boolean ``(n_times, n_receivers)`` window of
        the trace error.
    conforming_depths : list of float
        Horizontal interfaces of the meshes.
    components : int
        Components of the field: 1 (acoustic) or 2 (elastic).
    gradient_velocities : tuple of VelocityGrid
        Velocities of the gradient strategy when there are several
        (elastic: :math:`v_p` and :math:`v_s`); empty for the acoustic case.
    """

    pilot: TwoLevelPilot
    velocity: VelocityGrid
    domain: RectangularDomain
    window: Callable[[np.ndarray, int], np.ndarray]
    conforming_depths: list[float]
    components: int = 1
    gradient_velocities: tuple[VelocityGrid, ...] = ()


def velocity_from_npz(path: str, offset: float, key: str = "vp") -> VelocityGrid:
    """Build a material grid from the calibration-study file.

    Parameters
    ----------
    path : str
        ``.npz`` with ``key[ix, idepth]``, ``x_origin`` and ``h`` (km).
    offset : float
        Position subtracted from ``x`` (km), so that the domain starts at 0.
    key : str, optional
        Array to read: ``"vp"`` (the default), ``"vs"`` (km/s, converted
        from m/s when needed) or ``"rho"``.

    Returns
    -------
    VelocityGrid
        The property in spyro's ``(z, x)`` coordinates.
    """
    data = np.load(path)
    values = data[key].astype(float)
    if key != "rho" and values.max() > 100.0:
        values = values / 1000.0
    h = float(data["h"])
    n_depth = values.shape[1]
    # Rows of the grid go upwards: the deepest sample first.
    return VelocityGrid(values[:, ::-1].T, z0=-(n_depth - 1) * h,
                        x0=float(data["x_origin"]) - offset, dz=h, dx=h)


def build_problem(args: argparse.Namespace) -> MarmousiProblem:
    """Build the pilot and the geometry from the problem options.

    Parameters
    ----------
    args : argparse.Namespace
        Options added by :func:`add_problem_arguments`.

    Returns
    -------
    MarmousiProblem
        Pilot, velocity, domain and trace window.
    """
    elastic = args.wave == "elastic"
    if args.depth is not None:
        depth = args.depth
    elif elastic:
        depth = 1.6 - float(np.load(args.model)["z_top_km"])
    else:
        depth = 1.6
    if args.conforming_depths is not None:
        conforming_depths = list(args.conforming_depths)
    else:
        conforming_depths = [] if elastic else [-0.45125]
    # spyro expects 0 <= x <= length_x, so the window is shifted to start at
    # the left end of the pad; meshes and reports use these local positions.
    offset = args.x_range[0] - args.pad
    x0, x1 = args.pad, args.x_range[1] - offset
    domain = RectangularDomain(z_min=-depth - args.pad, x_min=0.0,
                               x_max=x1 + args.pad, pad=args.pad)
    velocity = velocity_from_npz(args.model, offset)
    sources = [(-0.05, x) for x in (x0 + 0.125 * (x1 - x0), 0.5 * (x0 + x1),
                                    x0 + 0.875 * (x1 - x0))]
    receivers = [(-0.10, x) for x in np.linspace(x0, x1, 101)]
    delay = 1.5 * np.sqrt(6.0) / (np.pi * args.frequency)

    def window(times: np.ndarray, shot: int) -> np.ndarray:
        """Traces after the sea-floor reflection plus a delay.

        Parameters
        ----------
        times : numpy.ndarray
            Sample times (s).
        shot : int
            Source index.

        Returns
        -------
        numpy.ndarray
            Boolean ``(n_times, n_receivers)``.
        """
        if elastic or args.window_delay < 0:
            return np.ones((len(times), len(receivers)), dtype=bool)
        zs, xs = sources[shot]
        zr = receivers[0][0]
        rx = np.array([r[1] for r in receivers])
        path = np.sqrt((rx - xs) ** 2 + (2 * args.water_depth + zs + zr) ** 2)
        start = delay + path / 1.5 + args.window_delay
        return times[:, None] > start[None, :]

    damping = (None if args.damping_reflection is None else
               {"pad_length": args.pad, "reflection": args.damping_reflection})
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped",
                    "degree": args.degree, "dimension": 2},
        "parallelism": {"type": "spatial"},
        "mesh": {"length_z": depth + args.pad,
                 "length_x": x1 - x0 + 2 * args.pad, "length_y": 0.0,
                 "mesh_type": "user_mesh"},
        "acquisition": {
            "source_type": "ricker", "source_locations": sources,
            "frequency": args.frequency, "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": receivers,
        },
        "absorving_boundary_conditions": {
            "status": True, "abc_type": "nrbc", "free_surface": not args.rigid_top,
            "damping_layer": damping},
        "time_axis": {"initial_time": 0.0, "final_time": args.final_time,
                      "dt": 1e-4, "amplitude": 1, "output_frequency": 10**9,
                      "gradient_sampling_frequency": 1},
        "visualization": {"forward_output": False, "forward_output_filename": None,
                          "fwi_velocity_model_output": False,
                          "velocity_model_filename": None, "gradient_output": False,
                          "gradient_filename": None, "adjoint_output": False,
                          "adjoint_filename": None, "debug_output": False},
    }
    sea_floor_step = getattr(args, "sea_floor_step", False)
    discontinuous = getattr(args, "discontinuous_velocity", False)
    if elastic and sea_floor_step:
        raise ValueError("--sea-floor-step is acoustic only")
    if not elastic:
        # 19/11/2026 (teste do fundo do mar exato): só a propagação muda; o desenho das
        # malhas (MarmousiProblem.velocity) continua com a grade original.
        propagation = velocity
        if sea_floor_step:
            if not conforming_depths:
                raise ValueError(
                    "--sea-floor-step needs the sea floor in --conforming-depths"
                )
            water = float(velocity.values[-1, 0])
            if abs(water - 1.5) > 1e-9:
                raise ValueError(
                    f"top row of the grid is {water} km/s, not the water (1.5)"
                )
            propagation = VelocityGrid(
                velocity.values,
                velocity.z0,
                velocity.x0,
                velocity.dz,
                velocity.dx,
                fixed_layer=(conforming_depths[0], water),
            )
        pilot = TwoLevelPilot(
            dictionary,
            propagation,
            window=window,
            dt_fraction=args.dt_fraction,
            accumulate_every=args.accumulate_every,
            progress_bar=not args.no_progress_bar,
            discontinuous_velocity=discontinuous,
        )
        return MarmousiProblem(pilot, velocity, domain, window, conforming_depths)

    # Elastic: vertical point forces, traction-free top (natural), local
    # absorbing condition on the bottom and sides (or, with ``--abc none``,
    # traction-free sides and bottom inside the damping layer). The material
    # placeholders are replaced by the pilot with the fields sampled on each
    # mesh.
    dictionary["acquisition"]["amplitude"] = np.array([1.0, 0.0])
    dictionary["synthetic_data"] = {"type": "object", "density": 1.0,
                                    "p_wave_velocity": 2.0, "s_wave_velocity": 1.0,
                                    "real_velocity_file": None}
    local = args.abc != "none"
    if not local and damping is None:
        raise ValueError("--abc none needs --damping-reflection")
    dictionary["absorving_boundary_conditions"] = {
        "status": True, "abc_type": "nrbc", "absorb_top": False,
        "absorb_bottom": local, "absorb_left": local, "absorb_right": local,
        "nrbc": {"type": args.abc if local else "Stacey", "dt_scheme": "backward"},
        "damping_layer": damping}
    vs = velocity_from_npz(args.model, offset, "vs")
    material = {
        "density": velocity_from_npz(args.model, offset, "rho"),
        "p_wave_velocity": velocity,
        "s_wave_velocity": vs,
    }
    pilot = TwoLevelPilot(
        dictionary,
        material,
        window=window,
        dt_fraction=args.dt_fraction,
        accumulate_every=args.accumulate_every,
        progress_bar=not args.no_progress_bar,
        discontinuous_velocity=discontinuous,
    )
    return MarmousiProblem(
        pilot,
        vs,
        domain,
        window,
        conforming_depths,
        components=2,
        gradient_velocities=(velocity, vs),
    )


def main() -> None:
    """Run the loop with the command-line settings.

    Returns
    -------
    None
        The report and meshes are written to the output directory.
    """
    args = parse_arguments()
    problem = build_problem(args)
    initial_cpw = args.initial_cpw if args.initial_cpw == "auto" else float(args.initial_cpw)
    parameters = LoopParameters(tolerance=args.tol, theta=args.theta,
                                initial_cpw=initial_cpw,
                                cpw_start=args.cpw_start,
                                cpw_factor=args.cpw_factor,
                                eta_reliable=args.eta_reliable, p0=args.p0,
                                max_iterations=args.max_iterations,
                                growth_min=args.growth_min,
                                growth_max=args.growth_max,
                                growth_safety=args.growth_safety, seed=args.seed)
    loop = AutomaticMeshAdaptation(args.strategy, problem.pilot,
                                   problem.velocity, problem.domain,
                                   args.frequency, args.degree, args.output,
                                   parameters, problem.conforming_depths,
                                   components=problem.components,
                                   gradient_velocities=problem.gradient_velocities)
    report = loop.run()
    SpyroEnsemble.print(
        f"accepted: {report['accepted']}  mesh: {report['accepted_mesh']}  "
        f"search work: {report['search_cost']['work']:.3e} DOF-steps")


if __name__ == "__main__":
    main()
