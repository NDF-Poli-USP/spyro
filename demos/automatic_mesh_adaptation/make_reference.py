"""Reference record of the Marmousi2 window on a fine uniform-CPW mesh.

``validate_against_reference.py`` measures the real trace error of a mesh
against an independent reference. For the acoustic case the reference comes
from the calibration study (U5m); this script builds one with spyro itself,
for problems the study does not cover (the elastic land window): a mesh with
``--cpw`` cells per wavelength of the sizing velocity (:math:`v_s` for the
elastic wave), run with ``dt_fraction`` of its critical step and sampled
every ``--sample-dt``.

The reference error is bounded by building two of them (e.g. C = 4 and
C = 6) and validating the coarser mesh against the finer reference.

Usage::

    mpiexec -x PYTHONPATH -n 4 python make_reference.py --wave elastic \\
        --model marmousi_window_elastic_s250.npz --frequency 3.5 \\
        --damping-reflection 1e-3 --cpw 6 --output references/elastic_C6.npz

Writes ``--output`` (``traces[shot, sample, receiver(, component)]``, ``dt``)
and the mesh next to it, with the same name and ``.msh``.

AI assistance: implementation by Claude (Anthropic), reviewed by the author.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import firedrake as fire
import numpy as np

from spyro.adaptivity import generate_mesh
from spyro.mpi.spyro_mpi import SpyroEnsemble
from marmousi_automatic_loop import add_problem_arguments, build_problem
from validate_against_reference import sampled_step, sampled_traces


def parse_arguments() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_problem_arguments(parser)
    parser.add_argument("--cpw", type=float, required=True,
                        help="cells per wavelength of the sizing velocity")
    parser.add_argument("--output", required=True, help="output .npz")
    parser.add_argument("--sample-dt", type=float, default=1e-3, help="s")
    parser.add_argument("--seed", type=int, default=0, help="gmsh seed")
    return parser.parse_args()


def main() -> None:
    """Build the mesh, propagate every shot and write the reference.

    Returns
    -------
    None
        The mesh and the ``.npz`` are written on rank 0.
    """
    args = parse_arguments()
    problem = build_problem(args)
    output = Path(args.output)
    mesh_file = output.with_suffix(".msh")
    comm = fire.COMM_WORLD
    if comm.rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        size = problem.velocity.scaled(1.0 / (args.cpw * args.frequency))
        generate_mesh(mesh_file, problem.domain, size, problem.conforming_depths,
                      seed=args.seed)
    comm.barrier()

    mesh = problem.pilot.load_meshes(str(mesh_file))[0]
    dofs = problem.components * fire.FunctionSpace(mesh, "KMV", args.degree).dim()
    dt, steps_per_sample = sampled_step(problem.pilot.critical_time_step(mesh),
                                        args.dt_fraction, args.sample_dt)
    SpyroEnsemble.print(f"{mesh_file.name}: C = {args.cpw:g}, {dofs} DOFs, "
                        f"dt = {1e3 * dt:.4f} ms")
    start = time.perf_counter()
    traces, seconds = sampled_traces(problem, mesh, dt, steps_per_sample)
    SpyroEnsemble.print(f"  {traces.shape[1]} samples per trace, "
                        f"{time.perf_counter() - start:.0f} s "
                        f"({', '.join(f'{s:.0f}' for s in seconds)} s per shot)")
    if comm.rank == 0:
        np.savez_compressed(output, traces=traces, dt=args.sample_dt,
                            step_dt=dt, cpw=args.cpw, dofs=dofs,
                            mesh=str(mesh_file))


if __name__ == "__main__":
    main()
