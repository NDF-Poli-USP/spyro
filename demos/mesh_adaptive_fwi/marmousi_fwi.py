r"""Mesh-adaptive FWI on a smoothed Marmousi2 window, acoustic or elastic.

The window, the pad and the acquisition are those of the mesh adaptation
demo (``demos/automatic_mesh_adaptation``): 9 km to 11 km of Marmousi2,
0.3 km of pad at the bottom and on both sides, sources at 50 m depth and
receivers at 100 m depth, a Ricker wavelet and one stage without a filter.
The controls live on a fixed parameter grid; each wave mesh is designed,
audited and changed by :class:`spyro.adaptivity.MeshAdaptiveFWI`, which
minimizes spyro's :class:`~spyro.reduced_functionals.FWIReducedFunctional`
(UFL-derived adjoint) with TAO.

``--wave acoustic`` (the default) inverts the P-wave velocity of the marine
window (``marmousi_window_s250.npz``) down to 1.6 km. The water layer is
known: the parameter grid fixes it above the sea floor and interpolates only
the sediment, the meshes have an edge on the sea floor and the velocity is
element-wise, so the sea floor is a sharp jump. The derivative is zero in the
water, and a gradient mask sets it to zero there explicitly. The misfit uses
the full traces; the audits and the noise level use the traces after the
sea-floor reflection (``--window-delay``).

``--wave elastic`` inverts the S-wave velocity of the land window below the
sea floor (``marmousi_window_elastic_s250.npz``, with ``vp``, ``vs``,
``rho`` and ``z_top_km``), with the density and the P-wave velocity fixed at
their true values. The sources are vertical point forces, the traces are
both displacement components, the top is traction free and the sides and
bottom are traction free inside a damping layer. The meshes are sized by
:math:`v_s`; misfit, audits and noise use the full traces. With
``--elastic-controls vs+vp`` the P-wave velocity is inverted too, and
``--stages vs:10,vp:10`` moves the two in turn (see
:class:`spyro.adaptivity.Stage`): each stage runs TAO on its controls only,
from the model the previous stage left.

The time step is computed at the upper bounds of the controls, so that every
model TAO tries is stable. The uniform upper bound of the P-wave velocity
(``--upper-factor`` times its largest true value) puts the fastest velocity in
the small elements of the slow shallow layers and cuts the time step there;
``--vp-upper initial:1.3`` bounds it instead by 1.3 times the starting model
at each node, never above the uniform bound.

The starting model smooths the true slowness with a Gaussian of ``--sigma``
(below the sea floor in the acoustic case). Two steps::

    python marmousi_fwi.py --prepare --data data_5hz.npz
    python marmousi_fwi.py --data data_5hz.npz --strategy adjoint \
        --output results/adjoint_update

``--prepare`` propagates the observed data once, on a fine mesh, for every
case, and checks the starting model: the time shift between the traces of the
two models must stay below half a period. Each case writes
``report_fwi.json``, the meshes, the models and ``summary.json``.
``--fixed-mesh --design-once`` keeps the mesh designed and verified at the
starting model for the whole inversion, every stage included.
``--strategy uniform --uniform-size h`` runs TAO on a uniform mesh of size
``h`` without designing or auditing a mesh; ``--summarize`` writes
``summary.json`` again from the files of a finished case.

AI assistance: implementation by Claude (Anthropic), reviewed by the author.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import firedrake as fire
import numpy as np
from femwavemesh import RectangularDomain, VelocityGrid, generate_mesh
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

from spyro.adaptivity import MeshAdaptiveFWI, MeshPolicy, Stage, TwoLevelPilot
from spyro.adaptivity.fwi_loop import mesh_misfit
from spyro.reduced_functionals import ObservedData, ParameterGrid, TraceOperator
from spyro.tools.optimization import minimize_with_tao

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "automatic_mesh_adaptation")
)
from marmousi_automatic_loop import velocity_from_npz  # noqa: E402

DATA = Path(__file__).resolve().parents[3] / "experiments" / "kmv4_cpw_calibration"
DEFAULT_MODEL = {
    "acoustic": DATA / "data" / "marmousi_window_s250.npz",
    "elastic": DATA / "data" / "marmousi_window_elastic_s250.npz",
}
X_RANGE = (9.0, 11.0)
DEPTH = 1.6
PAD = 0.3
SEA_FLOOR = -0.45125
WATER_VELOCITY = 1.5
N_SOURCES = 6
N_RECEIVERS = 101
Window = Callable[[np.ndarray, int], np.ndarray]
#: Short names of the velocities on the command line.
CONTROL_NAMES = {"vs": "s_wave_velocity", "vp": "p_wave_velocity"}
#: Controls of ``--elastic-controls``, the one that sizes the meshes first.
ELASTIC_CONTROLS = {
    "vs": ("s_wave_velocity",),
    "vs+vp": ("s_wave_velocity", "p_wave_velocity"),
}


@dataclass
class Case:
    """The geometry, the models and the settings of one wave.

    Attributes
    ----------
    elastic : bool
        Whether the wave is elastic.
    domain : femwavemesh.RectangularDomain
        Domain with the pad.
    sources, receivers : list
        Positions ``(z, x)`` (km).
    dictionary : dict
        spyro model dictionary.
    true : dict of str to femwavemesh.VelocityGrid
        True value of each material parameter.
    control : str
        The parameter that sizes the meshes, the first one inverted.
    fixed : dict of str to femwavemesh.VelocityGrid or None
        The elastic parameters that are not inverted; ``None`` for the
        acoustic wave.
    conforming_depths : list of float
        Horizontal interfaces of every mesh.
    window : callable or None
        Window of the audits and of the noise level.
    controls : tuple of str
        Every parameter inverted on the grid, ``control`` first.
    """

    elastic: bool
    domain: RectangularDomain
    sources: list
    receivers: list
    dictionary: dict
    true: dict[str, VelocityGrid]
    control: str
    fixed: dict[str, VelocityGrid] | None
    conforming_depths: list[float]
    window: Window | None
    controls: tuple[str, ...]

    def material(self, values: dict[str, VelocityGrid] | None = None) -> object:
        """Return the material of the waves, as the pilot takes it.

        Parameters
        ----------
        values : dict of str to femwavemesh.VelocityGrid, optional
            Values of the inverted parameters; the true ones by default.

        Returns
        -------
        callable or dict
            The velocity of an acoustic wave, or the elastic material.
        """
        values = self.true if values is None else values
        if not self.elastic:
            return values[self.control]
        return {**self.fixed, **{name: values[name] for name in self.controls}}


def vp_upper_factor(text: str) -> float | None:
    """Read ``--vp-upper``.

    Parameters
    ----------
    text : str
        ``uniform``, or ``initial:F`` with a finite ``F >= 1``.

    Returns
    -------
    float or None
        ``F``, the factor over the starting P-wave velocity at each node, or
        ``None`` for the uniform bound.

    Raises
    ------
    argparse.ArgumentTypeError
        If ``text`` is neither form. A factor below one would put the
        starting model above its own bound.
    """
    if text == "uniform":
        return None
    kind, _, factor = text.partition(":")
    try:
        value = float(factor)
    except ValueError:
        value = float("nan")
    if kind != "initial" or not 1.0 <= value < np.inf:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not 'uniform' or 'initial:F' with a finite F >= 1."
        )
    return value


def parse_arguments() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wave", choices=["acoustic", "elastic"], default="acoustic")
    parser.add_argument(
        "--model", help="window (.npz) that generates the data; default by --wave"
    )
    parser.add_argument(
        "--data", required=True, help="observed data (.npz), written by --prepare"
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="propagate the observed data, check the starting model and stop",
    )
    parser.add_argument("--output", help="directory of the case")
    parser.add_argument(
        "--sources",
        type=int,
        default=N_SOURCES,
        help="number of sources, spread over the window",
    )
    parser.add_argument(
        "--receivers",
        type=int,
        default=N_RECEIVERS,
        help="number of receivers, from one end of the window to the other",
    )
    parser.add_argument(
        "--spatial",
        type=int,
        default=1,
        help="processes of each ensemble member (each group of shots)",
    )
    parser.add_argument(
        "--strategy",
        choices=["cpw", "gradient", "adjoint", "uniform"],
        default="adjoint",
        help="mesh design; 'uniform' inverts on a uniform mesh of "
        "--uniform-size, without designing or auditing a mesh",
    )
    parser.add_argument(
        "--uniform-size",
        type=float,
        default=0.075,
        help="km, size of the mesh of --strategy uniform",
    )
    parser.add_argument(
        "--fixed-mesh",
        action="store_true",
        help="keep the mesh verified at the starting model during the iterations",
    )
    parser.add_argument(
        "--design-once",
        action="store_true",
        help="design and verify the mesh at the first stage only, at the "
        "starting model, and keep it for the later stages; with --fixed-mesh "
        "the mesh never changes after that",
    )
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument(
        "--elastic-controls",
        choices=list(ELASTIC_CONTROLS),
        default="vs",
        help="elastic: the velocities inverted; the others are fixed at their "
        "true values",
    )
    parser.add_argument(
        "--stages",
        help="stages as 'vs:10,vp:10': each moves the listed controls (vs, vp "
        "or vs+vp) for that many iterations; default: one stage of "
        "--iterations that moves every control",
    )
    parser.add_argument("--frequency", type=float, default=5.0, help="Hz")
    parser.add_argument("--final-time", type=float, default=2.0, help="s")
    parser.add_argument("--degree", type=int, default=4, help="KMV degree")
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.4,
        help="km, Gaussian smoothing of the starting model",
    )
    parser.add_argument(
        "--grid-spacing", type=float, default=0.05, help="km, parameter grid"
    )
    parser.add_argument(
        "--observed-cpw",
        type=float,
        default=4.0,
        help="cells per wavelength of the mesh of the data",
    )
    parser.add_argument(
        "--observed-size",
        type=float,
        help="km: compute the data on a uniform mesh of this size instead",
    )
    parser.add_argument(
        "--record-dt",
        type=float,
        default=0.001,
        help="s, sampling of the stored data (with --observed-size)",
    )
    parser.add_argument(
        "--noise-fraction",
        type=float,
        default=0.05,
        help="noise level of each shot, relative to the norm of its observed "
        "data in the window of the audits",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        help="add white Gaussian noise of that norm, from this seed",
    )
    parser.add_argument(
        "--discrepancy",
        type=float,
        help="stop when the residual falls to this factor of the noise plus "
        "the modelling error",
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=0.5,
        help="gradient-error tolerance; negative drops the gradient criterion",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        nargs="*",
        default=[],
        help="iterations at which TAO restarts on the same mesh",
    )
    parser.add_argument(
        "--dt-fraction",
        type=float,
        default=0.7,
        help="fraction of the critical time step at the upper bound",
    )
    parser.add_argument(
        "--misfit-window",
        action="store_true",
        help="use the window of the audits in the misfit too",
    )
    parser.add_argument(
        "--upper-factor",
        type=float,
        default=1.1,
        help="upper bound over the largest true value of the control",
    )
    parser.add_argument(
        "--lower-factor",
        type=float,
        default=0.9,
        help="elastic: lower bound over the smallest true value of the control",
    )
    parser.add_argument(
        "--vp-upper",
        type=vp_upper_factor,
        default=None,
        metavar="{uniform,initial:F}",
        help="elastic, vs+vp: upper bound of vp, which sets the time step; "
        "'initial:F' is F times the starting vp at each node, never above "
        "the uniform bound (default: uniform, --upper-factor times the "
        "largest true vp)",
    )
    parser.add_argument("--audit-every", type=int, default=8)
    parser.add_argument(
        "--unified-mesh-rule",
        action="store_true",
        help="keep passing meshes and refine from the current mesh",
    )
    parser.add_argument(
        "--audit-only-on-prediction",
        action="store_true",
        help="disable periodic audits",
    )
    parser.add_argument(
        "--nrbc-dt-scheme",
        choices=("backward", "central"),
        default="backward",
        help="time discretization of the acoustic NRBC",
    )
    parser.add_argument("--max-dofs", type=int, default=30000)
    parser.add_argument(
        "--window-delay",
        type=float,
        default=0.12,
        help="acoustic: s after the sea-floor reflection where the window of "
        "the audits and of the noise starts; negative: full traces",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="write summary.json from the files of a finished inversion in "
        "--output, without running it",
    )
    args = parser.parse_args()
    if args.model is None:
        args.model = str(DEFAULT_MODEL[args.wave])
    return args


def reflection_window(
    sources: list, receivers: list, frequency: float, delay_after: float
) -> Window | None:
    """Return the window of the traces after the sea-floor reflection.

    The direct wave and the sea-floor reflection depend only on the water,
    which is known; the reflections of the sediment come after them.

    Parameters
    ----------
    sources, receivers : list
        Positions ``(z, x)`` (km).
    frequency : float
        Peak frequency of the Ricker wavelet (Hz), which sets its delay.
    delay_after : float
        Start of the window after the arrival of the sea-floor reflection
        (s). Negative: no window.

    Returns
    -------
    callable or None
        ``window(times, shot)``, boolean ``(n_times, n_receivers)``; ``None``
        for the full traces.
    """
    if delay_after < 0:
        return None
    wavelet_delay = 1.5 * np.sqrt(6.0) / (np.pi * frequency)
    receiver_x = np.array([r[1] for r in receivers])
    receiver_z = receivers[0][0]

    def window(times: np.ndarray, shot: int) -> np.ndarray:
        """Return the samples after the sea-floor reflection plus a delay.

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
        source_z, source_x = sources[shot]
        path = np.sqrt(
            (receiver_x - source_x) ** 2 + (2 * SEA_FLOOR - source_z - receiver_z) ** 2
        )
        start = wavelet_delay + path / WATER_VELOCITY + delay_after
        return np.asarray(times)[:, None] > start[None, :]

    return window


def build_case(args: argparse.Namespace) -> Case:
    """Return the geometry, models and dictionary of the wave of ``--wave``.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.

    Returns
    -------
    Case
        The case.
    """
    elastic = args.wave == "elastic"
    if not elastic and args.elastic_controls != "vs":
        raise SystemExit("--elastic-controls is for --wave elastic.")
    depth = DEPTH - float(np.load(args.model)["z_top_km"]) if elastic else DEPTH
    offset = X_RANGE[0] - PAD
    x0, x1 = PAD, X_RANGE[1] - offset
    domain = RectangularDomain(z_min=-depth - PAD, x_min=0.0, x_max=x1 + PAD, pad=PAD)
    sources = [
        (-0.05, x0 + (i + 0.5) * (x1 - x0) / args.sources) for i in range(args.sources)
    ]
    receivers = [(-0.10, x) for x in np.linspace(x0, x1, args.receivers)]
    dictionary = {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": args.degree,
            "dimension": 2,
        },
        "parallelism": {"type": "spatial"},
        "mesh": {
            "length_z": -domain.z_min,
            "length_x": domain.x_max,
            "length_y": 0.0,
            "mesh_type": "user_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": sources,
            "frequency": args.frequency,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": receivers,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
            "damping_layer": None,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": args.final_time,
            "dt": 1e-4,
            "amplitude": 1,
            "output_frequency": 10**9,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "forward_output_filename": None,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "gradient_output": False,
            "gradient_filename": None,
            "adjoint_output": False,
            "adjoint_filename": None,
            "debug_output": False,
        },
    }
    if not elastic:
        if args.nrbc_dt_scheme == "central":
            dictionary["absorving_boundary_conditions"]["nrbc"] = {
                "dt_scheme": "central"
            }
        grid = velocity_from_npz(args.model, offset)
        # The water as a fixed layer: a sharp jump at the sea floor.
        true = VelocityGrid(
            grid.values,
            grid.z0,
            grid.x0,
            grid.dz,
            grid.dx,
            fixed_layer=(SEA_FLOOR, WATER_VELOCITY),
        )
        window = reflection_window(
            sources, receivers, args.frequency, args.window_delay
        )
        return Case(
            False,
            domain,
            sources,
            receivers,
            dictionary,
            {"p_wave_velocity": true},
            "p_wave_velocity",
            None,
            [SEA_FLOOR],
            window,
            ("p_wave_velocity",),
        )
    # Vertical point forces, traction-free top, traction-free sides and
    # bottom inside the damping layer; the material placeholders are
    # replaced by the fields of each mesh.
    dictionary["acquisition"]["amplitude"] = np.array([1.0, 0.0])
    dictionary["synthetic_data"] = {
        "type": "object",
        "density": 1.0,
        "p_wave_velocity": 2.0,
        "s_wave_velocity": 1.0,
        "real_velocity_file": None,
    }
    dictionary["absorving_boundary_conditions"] = {
        "status": True,
        "abc_type": "nrbc",
        "absorb_top": False,
        "absorb_bottom": False,
        "absorb_left": False,
        "absorb_right": False,
        "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
        "damping_layer": {"pad_length": PAD, "reflection": 1e-3},
    }
    true = {
        name: velocity_from_npz(args.model, offset, key)
        for name, key in (
            ("density", "rho"),
            ("p_wave_velocity", "vp"),
            ("s_wave_velocity", "vs"),
        )
    }
    controls = ELASTIC_CONTROLS[args.elastic_controls]
    fixed = {name: field for name, field in true.items() if name not in controls}
    return Case(
        True,
        domain,
        sources,
        receivers,
        dictionary,
        true,
        "s_wave_velocity",
        fixed,
        [],
        None,
        controls,
    )


def shot_ensemble(args: argparse.Namespace) -> fire.Ensemble:
    """Return the ensemble of the shots.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.

    Returns
    -------
    firedrake.Ensemble
        Members of ``--spatial`` processes each; their number must divide the
        number of shots.
    """
    if fire.COMM_WORLD.size % args.spatial:
        raise SystemExit("The number of processes must be a multiple of --spatial.")
    if args.sources % (fire.COMM_WORLD.size // args.spatial):
        raise SystemExit("The number of ensemble members must divide --sources.")
    return fire.Ensemble(fire.COMM_WORLD, args.spatial)


def starting_model(
    case: Case, sigma: float, spacing: float = 0.01
) -> dict[str, VelocityGrid]:
    """Smooth the slowness of each inverted parameter.

    In the acoustic case only the sediment is smoothed, so that the water
    does not leak down; the water keeps its velocity.

    Parameters
    ----------
    case : Case
        The case.
    sigma : float
        Standard deviation of the Gaussian (km).
    spacing : float, optional
        Spacing of the grid of the smoothing (km). Default ``0.01``.

    Returns
    -------
    dict of str to femwavemesh.VelocityGrid
        The starting value of each inverted parameter.
    """
    z, x = case.domain.grid(spacing)
    Z, X = np.meshgrid(z, x, indexing="ij")
    width = sigma / spacing
    models = {}
    for name in case.controls:
        velocity = case.true[name](Z, X)
        inverted = (
            (velocity > WATER_VELOCITY + 1e-6).astype(float)
            if not case.elastic
            else np.ones_like(velocity)
        )
        weight = gaussian_filter(inverted, width, mode="nearest")
        slowness = gaussian_filter(inverted / velocity, width, mode="nearest")
        smooth = np.where(
            inverted > 0, weight / np.maximum(slowness, 1e-12), WATER_VELOCITY
        )
        models[name] = VelocityGrid(smooth, z[0], x[0], spacing, spacing)
    return models


def grid_nodes(grid: ParameterGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions of the values of the parameter grid.

    Parameters
    ----------
    grid : ParameterGrid
        Parameter grid.

    Returns
    -------
    tuple of numpy.ndarray
        Depths and horizontal positions, of shape ``grid.shape``.
    """
    z = grid.origin[0] + grid.dz * np.arange(grid.shape[0])
    x = grid.origin[1] + grid.dx * np.arange(grid.shape[1])
    return np.meshgrid(z, x, indexing="ij")


def time_shifts(observed: np.ndarray, synthetic: np.ndarray, dt: float) -> np.ndarray:
    """Return the lag of the largest cross-correlation of each pair of traces.

    Parameters
    ----------
    observed, synthetic : numpy.ndarray
        Records ``(n_samples, n_receivers)`` on the same time axis.
    dt : float
        Sampling interval (s).

    Returns
    -------
    numpy.ndarray
        Time shift of each receiver (s).
    """
    steps = observed.shape[0]
    size = 2 * steps
    correlation = np.fft.irfft(
        np.fft.rfft(observed, size, axis=0)
        * np.conj(np.fft.rfft(synthetic, size, axis=0)),
        size,
        axis=0,
    )
    lag = np.argmax(correlation, axis=0)
    return np.where(lag > steps, lag - size, lag) * dt


def data_mesh(
    args: argparse.Namespace, case: Case, path: Path, size: float | None
) -> Path:
    """Write the mesh of the data.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.
    case : Case
        The case.
    path : pathlib.Path
        Mesh file.
    size : float or None
        Uniform element size (km); ``None`` follows the sizing velocity with
        ``--observed-cpw`` cells per wavelength.

    Returns
    -------
    pathlib.Path
        The mesh file, written by the first process.
    """
    if fire.COMM_WORLD.rank == 0:
        if size is None:
            field = case.true[case.control].scaled(
                1.0 / (args.observed_cpw * args.frequency)
            )
        else:
            z, x = case.domain.grid(0.05)
            field = VelocityGrid(
                np.full((len(z), len(x)), float(size)), z[0], x[0], 0.05, 0.05
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_mesh(path, case.domain, field, case.conforming_depths)
    fire.COMM_WORLD.barrier()
    return path


def records_on(
    pilot: TwoLevelPilot, mesh_file: Path, target: np.ndarray
) -> tuple[list[np.ndarray], float, int, float]:
    """Propagate every shot on a mesh and resample the records.

    Parameters
    ----------
    pilot : TwoLevelPilot
        Builder of the waves, with the material to propagate.
    mesh_file : pathlib.Path
        Mesh.
    target : numpy.ndarray
        Times of the stored samples (s).

    Returns
    -------
    tuple
        The record of each shot at ``target``, the time step (half the
        critical one), the degrees of freedom and the wall time (s).
    """
    mesh = pilot.load_meshes(str(mesh_file))[0]
    dt = 0.5 * pilot.critical_time_step(mesh)
    dofs = pilot._wave(0, mesh).function_space.dim()
    start = time.perf_counter()
    records = []
    for record in pilot.shot_records(mesh, dt).values():
        # Row n of a spyro record is the state at n dt.
        times = np.arange(len(record)) * dt
        records.append(
            CubicSpline(times, record, axis=0)(np.clip(target, times[0], times[-1]))
        )
    return records, dt, dofs, time.perf_counter() - start


def prepare(args: argparse.Namespace) -> None:
    """Propagate the observed data and check the starting model.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.

    Returns
    -------
    None
        The data, their mesh and the check are written next to ``--data``.
    """
    case = build_case(args)
    ensemble = shot_ensemble(args)
    data = Path(args.data)
    pilot = TwoLevelPilot(
        case.dictionary,
        case.material(),
        discontinuous_velocity=not case.elastic,
        ensemble=ensemble,
    )
    mesh = data_mesh(args, case, data.with_suffix(".msh"), args.observed_size)
    if args.observed_size is not None:
        record_dt = args.record_dt
    else:
        # The time step of the mesh of the data.
        record_dt = 0.5 * pilot.critical_time_step(pilot.load_meshes(str(mesh))[0])
    target = np.arange(int(round(args.final_time / record_dt)) + 1) * record_dt
    records, dt, dofs, elapsed = records_on(pilot, mesh, target)
    check = {
        "wave": args.wave,
        "model": args.model,
        "sigma_km": args.sigma,
        "half_period_s": 0.5 / args.frequency,
        "sources": args.sources,
        "receivers": args.receivers,
        "reference": {
            "mesh": mesh.name,
            "size_km": args.observed_size,
            "dofs": dofs,
            "dt": dt,
            "seconds": elapsed,
        },
        "shots": [],
    }
    pilot.velocity = case.material(starting_model(case, args.sigma))
    synthetic, _, _, _ = records_on(pilot, mesh, target)
    for shot in range(args.sources):
        # The vertical component of an elastic record.
        observed, computed = (
            record[..., 0] if case.elastic else record
            for record in (records[shot], synthetic[shot])
        )
        # The direct wave is the same in both models and would hold the
        # correlation at zero lag: compare the traces of the audit window.
        late = (
            np.ones(observed.shape, dtype=bool)
            if case.window is None
            else case.window(target, shot)
        )
        shifts = time_shifts(late * observed, late * computed, record_dt)
        check["shots"].append(
            {
                "largest_shift_s": float(np.abs(shifts).max()),
                "median_shift_s": float(np.median(np.abs(shifts))),
                "relative_residual": float(
                    np.linalg.norm(records[shot] - synthetic[shot])
                    / np.linalg.norm(records[shot])
                ),
            }
        )
    largest = max(s["largest_shift_s"] for s in check["shots"])
    check["largest_shift_s"] = largest
    check["below_half_period"] = bool(largest < check["half_period_s"])
    if fire.COMM_WORLD.rank != 0:
        return
    np.savez(
        data,
        records=np.array(records),
        dt=record_dt,
        wave=args.wave,
        sigma=args.sigma,
        frequency=args.frequency,
        final_time=args.final_time,
        degree=args.degree,
        sources=args.sources,
        receivers=args.receivers,
        model=str(args.model),
        mesh=str(mesh),
        fine_dt=dt,
        controls=" ".join(case.controls),
    )
    data.with_suffix(".check.json").write_text(json.dumps(check, indent=1))
    print(
        f"[prepare] {args.wave}, {mesh.name}: {dofs} DOFs, dt = {dt:.3e} s, "
        f"{args.sources} shots in {elapsed:.0f} s, stored every {record_dt:.3e} s; "
        f"largest shift {1e3 * largest:.1f} ms, half period "
        f"{1e3 * check['half_period_s']:.0f} ms: "
        + (
            "starting model accepted"
            if check["below_half_period"]
            else "STARTING MODEL MAY CYCLE-SKIP"
        ),
        flush=True,
    )


def grid_models(
    args: argparse.Namespace, case: Case, comm: fire.MPI.Comm | None = None
) -> tuple[ParameterGrid, dict, dict, np.ndarray | None]:
    """Return the parameter grid with the true and starting models on it.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.
    case : Case
        The case.
    comm : mpi4py.MPI.Comm, optional
        Communicator of the grid, the spatial one of the ensemble member.

    Returns
    -------
    tuple
        The grid; the true and the starting values on it of each inverted
        parameter, keyed by name; and the mask of the nodes in the water
        (``None`` for the elastic land window).
    """
    layer = None if case.elastic else (SEA_FLOOR, WATER_VELOCITY)
    grid = ParameterGrid(
        case.domain, args.grid_spacing, "Q1", comm=comm, fixed_layer=layer
    )
    Z, X = grid_nodes(grid)
    start = starting_model(case, args.sigma)
    true_models = {name: case.true[name](Z, X) for name in case.controls}
    initial_models = {name: start[name](Z, X) for name in case.controls}
    water = None
    if not case.elastic:
        water = grid.above_layer(Z)
        initial_models[case.control][water] = WATER_VELOCITY
    return grid, true_models, initial_models, water


def invert_on_uniform_mesh(
    args: argparse.Namespace,
    case: Case,
    grid: ParameterGrid,
    initial_model: np.ndarray,
    observed: ObservedData,
    operator: TraceOperator,
    bounds: tuple,
    water: np.ndarray | None,
    noise_levels: list[float],
    ensemble: fire.Ensemble,
    output: Path,
) -> tuple[dict, np.ndarray]:
    """Run TAO on a uniform mesh, without designing or auditing a mesh.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.
    case : Case
        The case.
    grid : ParameterGrid
        Parameter grid, on the spatial communicator of the ensemble.
    initial_model : numpy.ndarray
        Starting model on the grid.
    observed : ObservedData
        Observed records.
    operator : TraceOperator
        Data processing of the misfit.
    bounds : tuple
        ``(lower, upper)`` on the grid.
    water : numpy.ndarray or None
        Mask of the water, where the derivative is zero.
    noise_levels : list of float
        Noise level of each shot.
    ensemble : firedrake.Ensemble
        Ensemble of the shots.
    output : pathlib.Path
        Directory of the case.

    Returns
    -------
    tuple
        The report (``report_fwi.json``, with ``history`` and ``events`` as
        the adaptive cases) and the final model.
    """
    lower, upper = bounds
    mesh = data_mesh(
        args,
        case,
        output / "meshes" / f"uniform_{1000 * args.uniform_size:.0f}m.msh",
        args.uniform_size,
    )
    misfit = mesh_misfit(
        case.dictionary,
        str(mesh),
        grid,
        {case.control: initial_model},
        observed,
        operator,
        {case.control: upper},
        material=case.fixed,
        dt_fraction=args.dt_fraction,
        gradient_mask=None if water is None else (~water).astype(float),
        discontinuous_velocity=not case.elastic,
        ensemble=ensemble,
    )
    functional = misfit.functional
    writer = ensemble.ensemble_comm.rank == 0
    root = fire.COMM_WORLD.rank == 0
    start = time.perf_counter()
    report = {
        "case": f"inversion on a uniform mesh of {args.uniform_size} km",
        "events": [],
        "history": [],
    }
    models = (
        fire.VTKFile(str(output / "models.pvd"), comm=grid.comm) if writer else None
    )

    def save(iteration: int, model: np.ndarray) -> None:
        """Write a model and the report, as the adaptive loop does.

        Parameters
        ----------
        iteration : int
            Iteration; 0 is the starting model.
        model : numpy.ndarray
            Model on the grid.
        """
        if writer:
            models.write(grid.function(model, name=case.control), time=iteration)
        if root:
            np.savez(output / f"model_iter{iteration:03d}.npz", **{case.control: model})
            (output / "report_fwi.json").write_text(json.dumps(report, indent=1))

    def record(
        iteration: int, value: float, controls: list, gradient_norm: float
    ) -> bool:
        """Keep each accepted iterate; stop at the discrepancy level.

        Parameters
        ----------
        iteration : int
            Iteration over the TAO solves.
        value : float
            Functional at the iterate.
        controls : list of firedrake.Function
            The iterate.
        gradient_norm : float
            TAO's norm of the projected gradient at the iterate.

        Returns
        -------
        bool
            Whether the residual reached the discrepancy level.
        """
        elapsed = time.perf_counter() - start
        report["history"].append(
            {
                "iteration": iteration,
                "stage": 0,
                "mesh": mesh.name,
                "dofs": misfit.dofs,
                "J": float(value),
                "gradient_norm": float(gradient_norm),
            }
        )
        report["events"].append(
            {
                "event": "iterate",
                "elapsed_s": round(elapsed, 1),
                "iteration": iteration,
                "J": float(value),
            }
        )
        save(iteration, grid.to_array(controls[0]))
        stop = args.discrepancy is not None and np.sqrt(
            2.0 * value
        ) <= args.discrepancy * np.linalg.norm(noise_levels)
        if stop:
            report["events"].append(
                {
                    "event": "discrepancy",
                    "elapsed_s": round(elapsed, 1),
                    "iteration": iteration,
                }
            )
        return stop

    save(0, initial_model)
    model, done = initial_model, 0
    # TAO restarts at --restarts, as the mesh changes of an adaptive case do.
    for stop in sorted(set(args.restarts) | {args.iterations}):
        if stop <= done:
            continue
        report["events"].append(
            {
                "event": "tao_start",
                "elapsed_s": round(time.perf_counter() - start, 1),
                "mesh": mesh.name,
                "dofs": misfit.dofs,
                "dt": misfit.dt,
                "steps": misfit.steps,
            }
        )
        offset = done
        functional.controls[0].update(grid.function(model))
        solution = minimize_with_tao(
            functional,
            bounds=[(grid.function(lower), grid.function(upper))],
            comm=grid.comm,
            options={
                "tao_gatol": 1e-14,
                "tao_grtol": 0.0,
                "tao_gttol": 0.0,
                "tao_max_it": stop - done,
            },
            record=lambda it, value, controls, norm, offset=offset: record(
                offset + it, value, controls, norm
            ),
        )
        model = grid.to_array(solution[0])
        done = len(report["history"])
        if done < stop or report["events"][-1]["event"] == "discrepancy":
            break
    solves = ensemble.ensemble_comm.allreduce(misfit.solves)
    report["elapsed_s"] = time.perf_counter() - start
    report["events"].append(
        {
            "event": "end",
            "elapsed_s": round(report["elapsed_s"], 1),
            "solves": solves,
            "work": solves * misfit.dofs * misfit.steps,
        }
    )
    if root:
        np.savez(output / "model_stage0.npz", **{case.control: model})
        (output / "report_fwi.json").write_text(json.dumps(report, indent=1))
    return report, model


def parse_stages(args: argparse.Namespace, case: Case) -> list[Stage]:
    """Return the stages of ``--stages``, or one stage of ``--iterations``.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.
    case : Case
        The case.

    Returns
    -------
    list of Stage
        The stages, each with the controls it moves.

    Raises
    ------
    SystemExit
        If a stage is not ``name:iterations``, with ``name`` among ``vs``,
        ``vp`` and ``vs+vp`` and inverted, and a positive number of
        iterations.
    """
    if args.stages is None:
        return [Stage(args.iterations)]
    stages = []
    for item in args.stages.split(","):
        names, _, iterations = item.strip().partition(":")
        controls = tuple(CONTROL_NAMES.get(name) for name in names.split("+"))
        if (
            not iterations.isdigit()
            or int(iterations) <= 0
            or not set(controls) <= set(case.controls)
        ):
            raise SystemExit(
                f"--stages: {item!r} is not 'name:iterations' with a name among "
                f"{sorted(n for n, c in CONTROL_NAMES.items() if c in case.controls)}."
            )
        stages.append(Stage(int(iterations), controls=controls))
    return stages


def control_bounds(
    args: argparse.Namespace,
    case: Case,
    true_models: dict[str, np.ndarray],
    initial_models: dict[str, np.ndarray],
    water: np.ndarray | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the lower and upper bounds of each control on the grid.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings: ``upper_factor``, ``lower_factor`` and
        ``vp_upper``.
    case : Case
        The case; only ``case.elastic`` is read.
    true_models, initial_models : dict of str to numpy.ndarray
        True and starting values of each control on the grid.
    water : numpy.ndarray or None
        Mask of the nodes in the water (acoustic case).

    Returns
    -------
    dict of str to tuple of numpy.ndarray
        ``(lower, upper)`` of each control. The upper bound is
        ``--upper-factor`` times the largest true value (the water velocity in
        the water). With ``--vp-upper initial:F`` the one of the P-wave
        velocity is ``F`` times its starting value at each node, never above
        that uniform bound.

    Raises
    ------
    SystemExit
        If ``--vp-upper initial:F`` is given and the P-wave velocity is not an
        elastic control.

    Notes
    -----
    The loop computes the time step at the upper bounds, so that every model
    TAO tries is stable. The meshes follow :math:`v_s`, and the uniform bound
    puts the fastest P-wave velocity in the small elements of the slow
    shallow layers; the bound by the starting model keeps it local.
    """
    vp = CONTROL_NAMES["vp"]
    if args.vp_upper is not None and not (case.elastic and vp in true_models):
        raise SystemExit("--vp-upper initial:F needs --elastic-controls vs+vp.")
    bounds = {}
    for name, true_model in true_models.items():
        largest = args.upper_factor * float(true_model.max())
        if case.elastic:
            lower = np.full(
                true_model.shape, args.lower_factor * float(true_model.min())
            )
            upper = np.full(true_model.shape, largest)
            if name == vp and args.vp_upper is not None:
                upper = np.minimum(args.vp_upper * initial_models[name], largest)
            bounds[name] = (lower, upper)
        else:
            lower = np.full(true_model.shape, WATER_VELOCITY)
            bounds[name] = (lower, np.where(water, WATER_VELOCITY, largest))
    return bounds


def run_case(args: argparse.Namespace) -> None:
    """Run the inversion of one case.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings.

    Returns
    -------
    None
        The results are written to ``--output``.
    """
    stored = np.load(args.data)
    if str(stored["wave"]) != args.wave:
        raise ValueError(f"{args.data} holds {stored['wave']} data, not {args.wave}.")
    for name in ("sigma", "frequency", "final_time", "degree"):
        if float(stored[name]) != float(getattr(args, name)):
            raise ValueError(
                f"--{name.replace('_', '-')} differs from the one of {args.data}: "
                "prepare the data again."
            )
    for name in ("sources", "receivers"):
        if int(stored[name]) != getattr(args, name):
            raise ValueError(f"--{name} differs from the one of {args.data}.")
    records = [np.array(record) for record in stored["records"]]
    record_dt = float(stored["dt"])
    case = build_case(args)
    if "controls" in stored and str(stored["controls"]) != " ".join(case.controls):
        raise ValueError(
            f"--elastic-controls differs from the one of {args.data}: its "
            "starting model was checked with other controls."
        )
    ensemble = shot_ensemble(args)
    grid, true_models, initial_models, water = grid_models(args, case, ensemble.comm)
    stages = parse_stages(args, case)
    bounds = control_bounds(args, case, true_models, initial_models, water)
    audit = TraceOperator(case.window)
    norms = [
        TraceOperator.norm(audit.apply(record, record_dt, shot), record_dt)
        for shot, record in enumerate(records)
    ]
    noise_levels = [args.noise_fraction * norm for norm in norms]
    if args.noise_seed is not None:
        # The same seed on every process and in every case: paired replicas.
        rng = np.random.default_rng(args.noise_seed)
        for shot, record in enumerate(records):
            noise = rng.standard_normal(record.shape)
            in_window = TraceOperator.norm(
                audit.apply(noise, record_dt, shot), record_dt
            )
            record += noise_levels[shot] / in_window * noise
    observed = ObservedData(records, record_dt)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    misfit_window = case.window if args.misfit_window else None
    if args.strategy == "uniform":
        if len(case.controls) > 1 or args.stages is not None:
            raise SystemExit("--strategy uniform inverts one control in one stage.")
        report, final_model = invert_on_uniform_mesh(
            args,
            case,
            grid,
            initial_models[case.control],
            observed,
            TraceOperator(misfit_window),
            bounds[case.control],
            water,
            noise_levels,
            ensemble,
            output,
        )
        final_models = {case.control: final_model}
    else:
        policy = MeshPolicy(
            noise_level=noise_levels,
            xi=None if args.xi < 0 else args.xi,
            strategy=args.strategy,
            update_during_iterations=not args.fixed_mesh,
            design_each_stage=not args.design_once,
            unified_rule=args.unified_mesh_rule,
            audit_only_on_prediction=args.audit_only_on_prediction,
            audit_every=args.audit_every,
            max_dofs=args.max_dofs,
            dt_fraction=args.dt_fraction,
            discrepancy=args.discrepancy,
            restarts=tuple(args.restarts),
        )
        fwi = MeshAdaptiveFWI(
            case.dictionary,
            case.domain,
            grid,
            initial_models if case.elastic else initial_models[case.control],
            observed,
            stages,
            policy,
            bounds=bounds if case.elastic else bounds[case.control],
            output_dir=output,
            conforming_depths=case.conforming_depths,
            tao_options={"tao_gatol": 1e-14, "tao_grtol": 0.0, "tao_gttol": 0.0},
            window=misfit_window,
            audit_window=case.window,
            gradient_mask=None if water is None else (~water).astype(float),
            discontinuous_velocity=not case.elastic,
            ensemble=ensemble,
            material=case.fixed,
        )
        report = fwi.run()
        final_models = fwi.model
    write_summary(args, case, report, final_models, report["elapsed_s"], ensemble.comm)


def summarize(args: argparse.Namespace) -> None:
    """Write ``summary.json`` of a case whose inversion has finished.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings, the same as those of the run.

    Returns
    -------
    None
        ``summary.json`` and the true and starting models are written to
        ``--output``.
    """
    output = Path(args.output)
    report = json.loads((output / "report_fwi.json").read_text())
    if report["events"][-1]["event"] != "end":
        raise SystemExit(f"{output}: the inversion has not finished.")
    case = build_case(args)
    # The model the last stage ends with.
    stages = sorted(output.glob("model_stage*.npz"), key=lambda p: int(p.stem[11:]))
    with np.load(stages[-1]) as last:
        final = {name: last[name] for name in case.controls}
    write_summary(args, case, report, final, report["events"][-1]["elapsed_s"])


def bandlimited_floor(
    true_model: np.ndarray, region: np.ndarray, spacing: float, frequency: float
) -> float:
    r"""Return an approximate error floor of an inversion of the band.

    The spectrum of the true model is cut at the wavenumber
    :math:`2/\lambda`, with :math:`\lambda` the wavelength at the peak
    frequency and the median velocity of the region; the error of the result
    in the region is the floor. The grid is not periodic, so the floor is
    indicative only.

    Parameters
    ----------
    true_model : numpy.ndarray
        True model on the grid.
    region : numpy.ndarray
        Mask of the region of the error.
    spacing : float
        Grid spacing (km).
    frequency : float
        Peak frequency (Hz).

    Returns
    -------
    float
        RMS of the true model minus its band-limited part, in the region.
    """
    wavelength = float(np.median(true_model[region])) / frequency
    mean = float(true_model.mean())
    spectrum = np.fft.fft2(true_model - mean)
    kz = np.fft.fftfreq(true_model.shape[0], spacing)
    kx = np.fft.fftfreq(true_model.shape[1], spacing)
    keep = np.hypot(*np.meshgrid(kz, kx, indexing="ij")) <= 2.0 / wavelength
    limited = mean + np.real(np.fft.ifft2(spectrum * keep))
    return float(np.sqrt(np.mean((limited - true_model)[region] ** 2)))


def write_summary(
    args: argparse.Namespace,
    case: Case,
    report: dict,
    final_models: dict[str, np.ndarray],
    elapsed: float,
    comm: fire.MPI.Comm | None = None,
) -> None:
    """Write the summary of a case and the true and starting models.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line settings of the case.
    case : Case
        The case.
    report : dict
        Report of the inversion (``report_fwi.json``).
    final_models : dict of str to numpy.ndarray
        Final value on the grid of each inverted parameter.
    elapsed : float
        Wall time of the inversion (s).
    comm : mpi4py.MPI.Comm, optional
        Communicator of the grid.

    Returns
    -------
    None
        ``summary.json``, ``model_true.npy``, ``model_initial.npy`` and
        ``model_region.npy`` (the region of the errors) are written to
        ``--output`` by the first process. The models are those of
        ``case.control``; with more controls, ``model_true.npz`` and
        ``model_initial.npz`` hold every one, and ``summary.json`` has the
        errors of each under ``by_control``.
    """
    grid, true_models, initial_models, water = grid_models(args, case, comm)
    Z, X = grid_nodes(grid)
    inverted = case.domain.in_interior(Z, X)
    if water is not None:
        inverted &= ~water
    shallow = inverted & (Z >= -1.0)

    def model_error(
        name: str, model: np.ndarray, region: np.ndarray = inverted
    ) -> float:
        """Return the root mean square error of a model in a region.

        Parameters
        ----------
        name : str
            The inverted parameter.
        model : numpy.ndarray
            Its model on the grid.
        region : numpy.ndarray, optional
            Mask of the region; the default is the inverted region outside
            the pad.

        Returns
        -------
        float
            Error (km/s).
        """
        return float(np.sqrt(np.mean((model - true_models[name])[region] ** 2)))

    by_control = {}
    for name in case.controls:
        initial = model_error(name, initial_models[name])
        final = model_error(name, final_models[name])
        floor = bandlimited_floor(
            true_models[name], inverted, args.grid_spacing, args.frequency
        )
        by_control[name] = {
            "model_rms_error_initial": initial,
            "model_rms_error_final": final,
            "model_rms_error_shallow": model_error(name, final_models[name], shallow),
            "model_rms_error_deep": model_error(
                name, final_models[name], inverted & ~shallow
            ),
            "bandlimited_floor": floor,
            "recoverable_gap_closed": (initial - final) / (initial - floor),
        }
    events, history = report["events"], report["history"]
    final_audits = [e for e in events if e["event"] == "final_audit"]
    summary = {
        "wave": args.wave,
        "control": case.control,
        "controls": list(case.controls),
        "stages": args.stages,
        "strategy": args.strategy,
        "update_during_iterations": not args.fixed_mesh,
        "design_each_stage": not args.design_once,
        "data": str(args.data),
        "model": args.model,
        "sources": args.sources,
        "receivers": args.receivers,
        "audit_window_delay_s": None if case.window is None else args.window_delay,
        "misfit_window": args.misfit_window,
        "vp_upper": "uniform" if args.vp_upper is None else f"initial:{args.vp_upper}",
        "iterations": len(history),
        "meshes_used": list(dict.fromkeys(h["mesh"] for h in history)),
        "final_dofs": history[-1]["dofs"] if history else None,
        "J_first": history[0]["J"] if history else None,
        "J_last": history[-1]["J"] if history else None,
        **by_control[case.control],
        "by_control": by_control,
        "final_audit_worst_ratio": (
            final_audits[-1]["worst_ratio"] if final_audits else None
        ),
        "tao_restarts": sum(e["event"] == "tao_start" for e in events),
        "noise_seed": args.noise_seed,
        "noise_fraction": args.noise_fraction,
        "work_dof_steps": sum(e.get("work", 0) for e in events),
        "elapsed_s": elapsed,
    }
    if fire.COMM_WORLD.rank == 0:
        output = Path(args.output)
        np.save(output / "model_true.npy", true_models[case.control])
        np.save(output / "model_initial.npy", initial_models[case.control])
        np.save(output / "model_region.npy", inverted)
        if len(case.controls) > 1:
            np.savez(output / "model_true.npz", **true_models)
            np.savez(output / "model_initial.npz", **initial_models)
        (output / "summary.json").write_text(json.dumps(summary, indent=1))
        print("[summary] " + json.dumps(summary), flush=True)


def main() -> None:
    """Prepare the data or run one case.

    Returns
    -------
    None
        See :func:`prepare`, :func:`run_case` and :func:`summarize`.
    """
    args = parse_arguments()
    if args.prepare:
        prepare(args)
    elif args.output is None:
        raise SystemExit("--output is required to run a case.")
    elif args.summarize:
        summarize(args)
    else:
        run_case(args)


if __name__ == "__main__":
    main()
