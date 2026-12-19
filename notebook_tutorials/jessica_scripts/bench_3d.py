"""Time a few forward steps of ``large_3d_non_planar`` at a chosen cpw.

The case is the one in ``fluid_solid_coupled_forward.py``, without field output.
Run it in two steps, from this folder:

1. ``python bench_3d.py mesh CPW`` (serial): generate the gmsh mesh once.
2. ``mpiexec -n N python bench_3d.py run CPW NSTEP DT``: read that mesh and time
   ``NSTEP`` steps of size ``DT``.

The mesh is generated apart because, with one source, every MPI rank is ensemble
rank 0 and would run gmsh and write the same file. It is read here with
``firedrake.Mesh``, as spyro reads the mesh it generates: the ``mesh_file`` path
distributes KMV meshes without overlap, which leaves the fluid-solid interface
facets on partition boundaries without their other cell (NaN normals).
"""

import resource
import sys
import time
from pathlib import Path

import firedrake as fire
from mpi4py import MPI

import fluid_solid_coupled_forward as fsc
from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave


def main(mode: str, cpw: float, nstep: int, dt: float) -> None:
    """Build the case and either stop after the mesh or time the forward.

    Parameters
    ----------
    mode : str
        ``"mesh"`` to generate the mesh, ``"run"`` to time the forward.
    cpw : float
        Cells per wavelength of the mesh.
    nstep : int
        Number of time steps to run.
    dt : float
        Time step in seconds.
    """
    comm = MPI.COMM_WORLD
    out = Path("results") / f"bench3d_cpw{cpw:g}"
    mesh_file = out / "mesh" / "m__mesh.msh"
    if comm.rank == 0:
        (out / "mesh").mkdir(parents=True, exist_ok=True)
        (out / "run").mkdir(exist_ok=True)
    comm.barrier()

    case = fsc.large_3d_non_planar()
    case.update(
        cells_per_wavelength=cpw,
        dt=dt,
        final_time=nstep * dt,
        output_frequency=10**9,
    )
    d = fsc.build_dictionary(
        case, "iso", "exact", "elastic", out / "mesh" / "m", out / "run" / "r"
    )
    d["visualization"]["forward_output"] = False
    d["visualization"]["sigma_zz_output"] = False
    if mode == "run":
        if not mesh_file.exists():
            raise FileNotFoundError(f"{mesh_file}: run 'python bench_3d.py mesh {cpw:g}'")
        d["mesh"]["user_mesh"] = fire.Mesh(str(mesh_file), comm=comm)

    t0 = time.perf_counter()
    w = AcousticElasticWave(dictionary=d)
    setup = time.perf_counter() - t0
    mem = comm.reduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, op=MPI.SUM)
    # dim() is collective, so every rank calls it.
    dofs = [V.dim() for V in (w.fluid_function_space, w.solid_function_space)]
    if comm.rank == 0:
        print(
            f"SETUP {setup:.0f}s ranks={comm.size} dofs={sum(dofs)} "
            f"fluid={dofs[0]} solid={dofs[1]} mem_total={mem / 1024**2:.1f}GB",
            flush=True,
        )
    if mode == "mesh":
        return

    comm.barrier()
    t1 = time.perf_counter()
    w.forward_solve()
    comm.barrier()
    t = time.perf_counter() - t1
    mem = comm.reduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, op=MPI.SUM)
    if comm.rank == 0:
        print(
            f"FORWARD ranks={comm.size} steps={nstep} total={t:.1f}s "
            f"per_step={t / nstep:.3f}s mem_total={mem / 1024**2:.1f}GB",
            flush=True,
        )


if __name__ == "__main__":
    MODE = sys.argv[1]
    CPW = float(sys.argv[2])
    NSTEP = int(sys.argv[3]) if MODE == "run" else 1
    DT = float(sys.argv[4]) if MODE == "run" else 5.5e-5
    main(MODE, CPW, NSTEP, DT)
