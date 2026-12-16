"""Automatic mesh loop on the 3D SEG/EAGE Salt window: CPW or adjoint.

The 3D acoustic cases of the article's matrix, run in spyro: KMV3
tetrahedra, the two-level pilot with spyro's UFL-derived adjoint, and the
loop of :class:`~spyro.adaptivity.automatic_loop.AutomaticMeshAdaptation3D`
with :math:`d = 3` and the rules of the v4 loop (initial CPW phase from
:math:`C = 1.33` by :math:`1.5^{2/3}`, rate in :math:`[0.5, 6]`, growth in
:math:`[1.15, 2]`, order :math:`q` among 2.7, 6 and 14, correction
refinement, at most 8 iterations and 2 million coarse DOFs).

Cases (``--case``): ``suavizado``, the Salt window smoothed by 250 m
(``salt_s250_x6p9_y4p4_d2p4.npz``), and ``verdadeiro``, the true model: water
at 1.5 km/s above a faceted sea floor (marker 7, conforming meshes) and the
rock velocity of ``salt_true_x6p6_y4p1_d2p7.npz`` below. Both files are read
from ``--model-dir``; they are not part of spyro.

Acquisition (v4): 9 sources on a 3 x 3 grid 400 m apart at 20 m depth and
225 receivers on a 15 x 15 grid at 40 m depth; the error and the adjoint
functional use the whole traces of the receivers 250 m or more (horizontally)
from the source. A pressure-free top, first-order non-reflecting bottom and
sides, and a quadratic damping layer (:math:`R = 10^{-3}`) in the 0.3 km pad.

Usage::

    mpiexec -n 36 python salt3d_automatic_loop.py --model-dir data \\
        --case suavizado --frequency 5 --final-time 2.5 --strategy adjoint \\
        --tol 0.05 --spatial 12 --checkpoint-snapshots 300 \\
        --output results/s250_5hz_adjoint

Outputs ``report_<strategy>.json`` (the format of the 2D loop) and the meshes
in ``--output``. ``--article-v4`` redoes the loop with the decisions of the
article's phase 5: nodal velocity, floor from the target budget, no choice of
:math:`q` and no correction refinement.

Notes
-----
spyro replaces FIAT's KMV3 tetrahedron by a permutation-invariant one
(:mod:`spyro.utils.kmv3_tetrahedron`). A TSFC kernel compiled without that
correction is reused silently, so this script keeps its kernels in a cache
of its own (``--kernel-cache``), set before Firedrake is imported.

AI assistance: implementation by Claude (Anthropic), to be reviewed by the
author.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np

#: Physical window and acquisition of the v4 campaign (km).
SOURCE_DEPTH = -0.02
RECEIVER_DEPTH = -0.04
SOURCES_X = (7.15, 7.55, 7.95)
SOURCES_Y = (4.65, 5.05, 5.45)
MIN_OFFSET = 0.25
WATER_VELOCITY = 1.5
#: Output interval of the traces (s); the time step divides it.
OUTPUT_DT = 1e-3


def parse_arguments() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="folder of salt_s250_x6p9_y4p4_d2p4.npz and, for "
        "the true model, salt_true_x6p6_y4p1_d2p7.npz",
    )
    parser.add_argument(
        "--case", choices=("suavizado", "verdadeiro"), default="suavizado"
    )
    parser.add_argument(
        "--frequency", type=float, default=5.0, help="peak frequency of the Ricker (Hz)"
    )
    parser.add_argument("--final-time", type=float, default=2.5, help="(s)")
    parser.add_argument("--strategy", choices=("adjoint", "cpw"), default="adjoint")
    parser.add_argument("--tol", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-snapshots",
        type=int,
        default=None,
        help="checkpoints of each coarse forward (default: " "store every state)",
    )
    parser.add_argument("--checkpoint-storage", choices=("ram", "disk"), default="ram")
    parser.add_argument(
        "--spatial",
        type=int,
        default=None,
        help="processes per ensemble member (default: all " "processes on every shot)",
    )
    parser.add_argument(
        "--velocity",
        choices=("nodal", "broken"),
        default=None,
        help="sample the velocity at the nodes or element by "
        "element (default: nodal for suavizado and "
        "--article-v4, broken for verdadeiro)",
    )
    parser.add_argument(
        "--cfl",
        type=float,
        default=0.4,
        help="time step: the largest divisor of 1 ms below "
        "cfl times the critical step of the refined mesh",
    )
    parser.add_argument(
        "--article-v4",
        action="store_true",
        help="the decisions of the article's phase 5",
    )
    parser.add_argument(
        "--floor-budget", choices=("target", "parent"), default="target"
    )
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument(
        "--kernel-cache",
        type=Path,
        default=None,
        help="TSFC kernel cache (default: <output>/tsfc)",
    )
    return parser.parse_args()


def acquisition() -> tuple[list[tuple], list[tuple]]:
    """Sources and receivers of the v4 acquisition, in spyro's ``(z, x, y)``.

    Returns
    -------
    tuple of list
        The 9 sources and the 225 receivers.
    """
    from spyro.adaptivity.axes import to_spyro_axes

    sources = [(x, y, SOURCE_DEPTH) for y in SOURCES_Y for x in SOURCES_X]
    receivers = [
        (x, y, RECEIVER_DEPTH)
        for y in np.linspace(4.4, 5.8, 15)
        for x in np.linspace(6.9, 8.3, 15)
    ]
    return (
        [tuple(p) for p in to_spyro_axes(sources)],
        [tuple(p) for p in to_spyro_axes(receivers)],
    )


def offset_window(sources: list[tuple], receivers: list[tuple]):
    """Window of the whole traces of the receivers far enough from each source.

    Parameters
    ----------
    sources : list of tuple
        Sources ``(z, x, y)``.
    receivers : list of tuple
        Receivers ``(z, x, y)``.

    Returns
    -------
    callable
        ``window(times, shot)``, boolean ``(n_times, n_receivers)``.
    """
    points = np.asarray(receivers)

    def window(times: np.ndarray, shot: int) -> np.ndarray:
        """Receivers at least 250 m from the source, at every time.

        Parameters
        ----------
        times : numpy.ndarray
            Sample times.
        shot : int
            Source index.

        Returns
        -------
        numpy.ndarray
            Boolean ``(n_times, n_receivers)``.
        """
        source = np.asarray(sources[shot])
        offset = np.hypot(points[:, 1] - source[1], points[:, 2] - source[2])
        return np.broadcast_to(offset >= MIN_OFFSET, (len(times), len(points)))

    return window


def load_model(folder: Path, case: str):
    """The velocity model, its padded box and, for the true model, the floor.

    Parameters
    ----------
    folder : pathlib.Path
        Folder of the model files.
    case : str
        ``suavizado`` or ``verdadeiro``.

    Returns
    -------
    tuple
        :class:`femwavemesh.VelocityGrid3D` in ``(x, y, z)``,
        :class:`femwavemesh.BoxDomain` and
        :class:`femwavemesh.FacetedSurface` or ``None``.
    """
    from femwavemesh import BoxDomain, FacetedSurface, VelocityGrid3D

    with np.load(folder / "salt_s250_x6p9_y4p4_d2p4.npz") as data:
        x, y, depth = (np.asarray(data[k], float) for k in ("x_km", "y_km", "depth_km"))
        vp = np.asarray(data["vp"], float)
        water_depth = np.asarray(data["water_depth_km"], float)
        pad = float(data["pad_km"])
    domain = BoxDomain(x[0], x[-1], y[0], y[-1], -depth[-1], pad=pad)
    if case == "suavizado":
        return VelocityGrid3D(vp, x, y, depth), domain, None
    with np.load(folder / "salt_true_x6p6_y4p1_d2p7.npz") as data:
        axes = tuple(np.asarray(data[k], float) for k in ("x_km", "y_km", "depth_km"))
        if not all(np.allclose(a, b) for a, b in zip(axes, (x, y, depth))):
            raise ValueError("The true model is not on the grid of the smoothed one.")
        rock = np.asarray(data["vp_rocha"], float)
        sigma, spacing = float(data["fundo_sigma_km"]), float(data["fundo_passo_km"])
    floor = FacetedSurface.from_water_depth(water_depth, x, y, domain, sigma, spacing)
    return (
        VelocityGrid3D(rock, x, y, depth, fixed_layer=(floor, WATER_VELOCITY)),
        domain,
        floor,
    )


def model_dictionary(
    args: argparse.Namespace, domain, sources: list[tuple], receivers: list[tuple]
) -> dict:
    """Model dictionary of the 3D problem, for spyro.

    Parameters
    ----------
    args : argparse.Namespace
        The options.
    domain : femwavemesh.BoxDomain
        Padded box.
    sources : list of tuple
        Sources ``(z, x, y)``.
    receivers : list of tuple
        Receivers ``(z, x, y)``.

    Returns
    -------
    dict
        Model dictionary.
    """
    return {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 3, "dimension": 3},
        "parallelism": {"type": "spatial"},
        # spyro checks the points against [0, length]: the box ends there.
        "mesh": {
            "length_z": domain.z_max - domain.z_min,
            "length_x": domain.x_max,
            "length_y": domain.y_max,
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
            "damping_layer": {"pad_length": domain.pad, "reflection": 1e-3},
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": args.final_time,
            "dt": OUTPUT_DT,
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


def main() -> None:
    """Run the loop and write its report."""
    args = parse_arguments()
    cache = args.kernel_cache or args.output / "tsfc"
    # Before Firedrake is imported (see the notes of the module).
    os.environ["FIREDRAKE_TSFC_KERNEL_CACHE_DIR"] = str(cache.resolve())

    import firedrake as fire
    from checkpoint_schedules import StorageType

    from spyro.adaptivity import TwoLevelPilot
    from spyro.adaptivity.automatic_loop import (
        AutomaticMeshAdaptation3D,
        LoopParameters,
    )
    from spyro.adaptivity.axes import spyro_velocity
    from spyro.mpi.spyro_mpi import SpyroEnsemble

    velocity, domain, floor = load_model(args.model_dir, args.case)
    sources, receivers = acquisition()
    sampling = args.velocity or (
        "broken" if args.case == "verdadeiro" and not args.article_v4 else "nodal"
    )
    ensemble = (
        None if args.spatial is None else fire.Ensemble(fire.COMM_WORLD, args.spatial)
    )

    def article_step(critical: float) -> float:
        """The largest divisor of the output interval below ``cfl`` times
        the critical step.

        Parameters
        ----------
        critical : float
            Critical step of the refined mesh (s).

        Returns
        -------
        float
            Time step (s).
        """
        return OUTPUT_DT / math.ceil(OUTPUT_DT / (args.cfl * critical))

    pilot = TwoLevelPilot(
        model_dictionary(args, domain, sources, receivers),
        spyro_velocity(velocity),
        window=offset_window(sources, receivers),
        discontinuous_velocity=sampling == "broken",
        ensemble=ensemble,
        checkpoint_snapshots=args.checkpoint_snapshots,
        checkpoint_storage=(
            StorageType.DISK if args.checkpoint_storage == "disk" else StorageType.RAM
        ),
        dt_rule=article_step,
    )
    v4 = args.article_v4
    parameters = LoopParameters(
        tolerance=args.tol,
        theta=0.8,
        initial_cpw="auto",
        cpw_start=1.33,
        cpw_factor=1.5 ** (2.0 / 3.0),
        cpw_max=6.0,
        eta_reliable=0.3,
        p0=1.8,
        max_iterations=args.max_iterations,
        growth_min=1.15,
        growth_max=2.0,
        order=2.7,
        smoothing=0.084,
        cmax_ratio=1.25,
        dof_tolerance=0.03,
        clamp_rate=True,
        order_candidates=() if v4 else (2.7, 6.0, 14.0),
        correction_theta=None if v4 else 0.4,
        correction_target=0.9,
        max_dofs=2_000_000,
        floor_budget=args.floor_budget,
    )
    loop = AutomaticMeshAdaptation3D(
        args.strategy,
        pilot,
        velocity,
        domain,
        args.frequency,
        3,
        args.output,
        parameters,
        seafloor=floor,
    )
    loop.report["case"] = {
        "model": args.case,
        "velocity_sampling": sampling,
        "final_time_s": args.final_time,
        "cfl": args.cfl,
        "article_v4": v4,
        "sources": len(sources),
        "receivers": len(receivers),
        "checkpoint_snapshots": args.checkpoint_snapshots,
        "checkpoint_storage": args.checkpoint_storage,
    }
    report = loop.run()
    SpyroEnsemble.print(
        f"{args.strategy}: accepted={report['accepted']} "
        f"mesh={report['accepted_mesh']}"
    )


if __name__ == "__main__":
    main()
