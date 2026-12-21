import copy
from enum import Enum
from typing import Dict
from pydantic import BaseModel, computed_field
from pathlib import Path

from firedrake import Ensemble, COMM_WORLD, MeshGeometry, VTKFile
from mpi4py import MPI


class ParallelismType(Enum):
    AUTOMATIC = "automatic"
    SPATIAL = "spatial"
    CUSTOM = "custom"


class ParallelismConfig(BaseModel):
    number_of_sources: int

    @computed_field
    @property
    def shot_ids_per_propagation(self) -> list[list[int]]:
        return [[i] for i in range(0, self.number_of_sources)]

    def get_number_of_cores(self):
        pass


class AutomaticParallelism(ParallelismConfig):
    def get_number_of_cores(self):
        available_cores = COMM_WORLD.size
        if available_cores % self.number_of_sources != 0:
            raise ValueError(
                f"Available cores cannot be divided between sources equally {available_cores}/{self.number_of_sources}."
            )
        return available_cores // self.number_of_sources


class SpatialParallelism(ParallelismConfig):
    def get_number_of_cores(self):
        return COMM_WORLD.size


class CustomParallelism(ParallelismConfig):
    custom_shot_ids: list[list[int]]

    @computed_field
    @property
    def shot_ids_per_propagation(self) -> list[list[int]]:
        return self.custom_shot_ids

    def get_number_of_cores(self):
        available_cores = COMM_WORLD.size
        return available_cores // len(self.shot_ids_per_propagation)


class SpyroEnsemble:
    ensemble = None
    config: ParallelismConfig = None

    @classmethod
    def initialize_with_dict(cls, config: Dict, number_of_sources: int = None):

        parallelism_type = ParallelismType(config["type"])

        if parallelism_type == ParallelismType.CUSTOM:
            cls.initialize(
                CustomParallelism(
                    number_of_sources=number_of_sources,
                    custom_shot_ids=config["shot_ids_per_propagation"],
                )
            )
        elif parallelism_type == ParallelismType.AUTOMATIC:
            cls.initialize(AutomaticParallelism(number_of_sources=number_of_sources))
        elif parallelism_type == ParallelismType.SPATIAL:
            cls.initialize(SpatialParallelism(number_of_sources=number_of_sources))

    @classmethod
    def initialize(cls, config: ParallelismConfig):
        cls.ensemble = Ensemble(
            COMM_WORLD,
            config.get_number_of_cores(),
        )

        cls.config = config

        SpyroEnsemble.print(
            f"Parallelism type: {type(config)}",
        )

        cls.barrier()

    @classmethod
    def barrier(cls):
        cls.ensemble.comm.barrier()

    @classmethod
    def communicate(cls, array):
        if cls.ensemble.comm.size == 1:
            return array

        array_reduced = copy.copy(array)

        cls.print("Spatial parallelism, reducing to comm 0")

        cls.ensemble.comm.Allreduce(array, array_reduced, op=MPI.MAX)
        return array_reduced

    @classmethod
    def write_vtk(cls, filename: str, *functions, **kwargs) -> None:
        """Write ensemble-replicated fields to a VTK file once.

        Every ensemble member holds an identical copy of fields such as the
        velocity model, the control or the gradient. Only the first member
        writes them, on its spatial communicator, so that members do not race
        to create the same output directory and files.

        A VTK file holds fields of one mesh only. Fields on several meshes,
        such as the fluid and solid controls of a coupled inversion, are
        written to one file per mesh, named after it: ``control_0.pvd``
        becomes ``control_0_fluid.pvd`` and ``control_0_solid.pvd``.

        Parameters
        ----------
        filename : str
            Path of the ``.pvd`` file to write.
        *functions : firedrake.Function or firedrake.MeshGeometry
            Fields (or a mesh) to write, as accepted by
            ``firedrake.VTKFile.write``.
        **kwargs
            Keyword arguments forwarded to ``firedrake.VTKFile.write``, such
            as ``name``.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the fields span several meshes that share a name.
        """
        if cls.get_ensemble_rank() != 0:
            return
        if len(functions) < 2:
            VTKFile(filename, comm=cls.ensemble.comm).write(*functions, **kwargs)
            return
        by_mesh = {}
        for function in functions:
            mesh = (
                function
                if isinstance(function, MeshGeometry)
                else function.function_space().mesh()
            )
            by_mesh.setdefault(mesh, []).append(function)
        if len(by_mesh) == 1:
            VTKFile(filename, comm=cls.ensemble.comm).write(*functions, **kwargs)
            return
        names = [mesh.name for mesh in by_mesh]
        if len(set(names)) != len(names):
            raise ValueError(
                f"Cannot write {filename}: its fields are on meshes that share "
                f"a name, {names}, so their files would overwrite each other.",
            )
        path = Path(filename)
        for mesh, mesh_functions in by_mesh.items():
            VTKFile(
                str(path.with_name(f"{path.stem}_{mesh.name}{path.suffix}")),
                comm=cls.ensemble.comm,
            ).write(*mesh_functions, **kwargs)

    @classmethod
    def get_global_rank(cls) -> int:
        return cls.ensemble.global_comm.rank

    @classmethod
    def get_ensemble_rank(cls):
        return cls.ensemble.ensemble_comm.rank

    @classmethod
    def get_local_rank(cls):
        return cls.ensemble.comm.rank

    @classmethod
    def print(cls, string: str, end: str = "\n") -> None:
        """Print a string once, from global rank 0.

        Parameters
        ----------
        string : str
            Text to print.
        end : str, optional
            String appended after ``string``, as in the built-in ``print``.
            Pass ``""`` together with a leading ``"\\r"`` to redraw a progress
            line in place.
        """
        if cls.ensemble is None:
            print(string, end=end, flush=True)
            return

        if cls.get_global_rank() == 0:
            print(string, end=end, flush=True)

    @classmethod
    def run_in_one_core_and_broadcast(cls, fun):
        def wrapper(*args, **kwargs):
            if cls.ensemble is None:
                return fun(*args, **kwargs)

            result = None
            if cls.get_ensemble_rank() == 0 and cls.get_local_rank() == 0:
                result = fun(*args, **kwargs)

            result = cls.ensemble.ensemble_comm.bcast(result, root=0)
            result = cls.ensemble.comm.bcast(result, root=0)
            return result

        return wrapper

    @classmethod
    def run_in_one_core(cls, fun):
        def wrapper(*args, **kwargs):
            if cls.ensemble is None:
                raise RuntimeError("Ensemble not initialized")

            if cls.get_global_rank() == 0:
                return fun(*args, *kwargs)

            return

        return wrapper
