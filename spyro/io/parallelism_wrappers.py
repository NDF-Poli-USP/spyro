"""Parallelism decorators for use in the code base."""

import os
from mpi4py import MPI
import glob
import numpy as np
import firedrake as fire

from ..utils.partition import check_same_partition


def run_in_one_core_and_broadcast(func):
    def wrapper(*args, **kwargs):
        comm = args[0].comm
        if comm is None:
            return func(*args, **kwargs)
        else:
            result = None
            if getattr(comm, "ensemble_comm", None) is not None:
                # Handle ensemble communicator
                if comm.ensemble_comm.rank == 0 and comm.comm.rank == 0:
                    result = func(*args, **kwargs)
                # Broadcast within ensemble
                result = comm.ensemble_comm.bcast(result, root=0)
                # Broadcast within spatial communicator
                result = comm.comm.bcast(result, root=0)
            elif getattr(comm, "rank", None) is not None:
                # Handle regular communicator
                if comm.rank == 0:
                    result = func(*args, **kwargs)
                result = comm.bcast(result, root=0)
            return result

    return wrapper


def _run_for_each_shot(obj, func, *args, **kwargs):
    """Run a function for each shot in spatial parallelism."""
    results = []
    for snum in range(obj.number_of_sources):
        switch_serial_shot(obj, snum)
        results.append(func(*args, **kwargs))
    return results


def ensemble_shot_record(func):
    """Decorate to read and write shots for ensemble parallelism."""

    def wrapper(*args, **kwargs):
        obj = args[0]
        if obj.parallelism_type == "spatial" and obj.number_of_sources > 1:
            return _run_for_each_shot(obj, func, *args, **kwargs)

    return wrapper


def switch_serial_shot(
    wave, propagation_id, file_name=None, just_for_dat_management=False
):
    """Switch the current serial shots to specified propagation.

    Switches the current serial shots for a given wave to the shots identified
    by propagation ID.

    Parameters
    ----------
    wave : :class:`Wave`
        The wave object.
    propagation_id : int
        The propagation ID identifying which shots to load.
    file_name : str, optional
        The file name prefix. If None, loads from temporary files.
    just_for_dat_management : bool, optional
        Flag for data management. Default is False.

    Returns
    -------
    None
    """
    if file_name is None:
        forward_solution_filename = _shot_filename(
            propagation_id, wave, prefix="tmp_shot"
        )
        if os.path.exists(forward_solution_filename) or wave.forward_solution:
            # The adjoint propagator consumes forward_solution with pop(). When
            # switching to the next shot, reload saved snapshots even if the
            # in-memory list has been emptied.
            stacked_shot_arrays = np.load(forward_solution_filename)
            if not wave.forward_solution:
                rebuild_empty_forward_solution(wave, len(stacked_shot_arrays))
            for array_i, array in enumerate(stacked_shot_arrays):
                wave.forward_solution[array_i].dat.data[:] = array
        receiver_solution_filename = _shot_filename(
            propagation_id, wave, prefix="tmp_rec"
        )
    else:
        receiver_solution_filename = _shot_filename(
            propagation_id, wave, prefix=file_name, random_str_in_use=False
        )
    wave.forward_solution_receivers = np.load(
        receiver_solution_filename, allow_pickle=True
    )


def _shot_filename(propagation_id, wave, prefix="tmp", random_str_in_use=True):
    """Construct filename for shot/receiver data.

    Helper to construct filenames for shot/receiver data based on propagation
    and wave information.

    Parameters
    ----------
    propagation_id : int
        The index identifying the current propagation.
    wave : :class:`Wave`
        A Wave object containing shot and communication information. Must have:
        shot_ids_per_propagation, comm attributes.
    prefix : str, optional
        Prefix for the filename. Default is 'tmp'.
    random_str_in_use : bool, optional
        If True, includes random string and communicator rank in filename
        and uses '.npy' extension. If False, uses '.dat' extension.
        Default is True.

    Returns
    -------
    str
        The constructed filename.
    """
    shot_ids = wave.shot_ids_per_propagation[propagation_id]
    if random_str_in_use:
        id_str = wave.random_id_string
        spatialcomm = wave.comm.comm.rank
        comm__str = f"_comm{spatialcomm}"
        post_fix = "npy"
    else:
        id_str = ""
        comm__str = ""
        post_fix = "dat"
    return f"{prefix}{shot_ids}{comm__str}{id_str}.{post_fix}"


def rebuild_empty_forward_solution(wave, time_steps):
    """Rebuild the forward solution list with empty functions.

    Parameters
    ----------
    wave : :class:`Wave`
        The :class:`Wave` object to rebuild.
    time_steps : int
        Number of time steps to create functions for.

    Returns
    -------
    None
    """
    wave.forward_solution = []
    for i in range(time_steps):
        wave.forward_solution.append(fire.Function(wave.function_space))


def ensemble_save(func):
    """Decorate to save files with parallelism.

    Parameters
    ----------
    func : callable
        The wrapped function that performs the actual saving operation.
        Expected to accept a `Wave` based object as the first argument.

    Returns
    -------
    wrapper : callable
        A decorator function that wraps the original saving function with
        parallelism logic.

    Notes
    -----
    Handles saving in different scenarios:

    - For ensemble parallelism or single source: iterates through propagations
      in each core and saves when the propagation is owned by the current rank.
    - For spatial-only parallelism with multiple sources: loads shots from
      temporary files using the `switch_serial_shot` method and saves to named
      output files.
    - Requires first object to have attributes: `comm`, `parallelism_type`,
      `number_of_sources`, and `shot_ids_per_propagation`.
    - Temporary files are loaded via `switch_serial_shot()` when using
      spatial-only parallelism.
    """

    def wrapper(*args, **kwargs):
        obj = args[0]  # Requires first arg to be an instant or subclass of Wave
        _comm = obj.comm
        if obj.parallelism_type != "spatial" or obj.number_of_sources == 1:
            for propagation_id, shot_ids_in_propagation in enumerate(
                obj.shot_ids_per_propagation
            ):
                if is_owner(_comm, propagation_id) and _comm.comm.rank == 0:
                    func(obj, **dict(kwargs, shot_ids=shot_ids_in_propagation))
        else:
            # For spatial parallelism: load propagation data from tmp files
            # (no file_name) then save wanted data to named files
            for snum in range(obj.number_of_sources):
                switch_serial_shot(obj, snum, file_name=None)  # Load from tmp files
                if _comm.comm.rank == 0:
                    func(obj, **dict(kwargs, shot_ids=[snum]))

    return wrapper


def ensemble_load(func):
    """Decorate to load shots for ensemble parallelism.

    For spatial parallelism with multiple sources, loads from named files
    directly.

    Parameters
    ----------
    func : callable
        The wrapped function that performs the actual loading operation.
        Expected to accept a :class:`Wave` based object as first argument.

    Returns
    -------
    wrapper : callable
        A decorator function that wraps the original loading function with
        parallelism logic.
    """

    def wrapper(*args, **kwargs):
        obj = args[0]
        _comm = obj.comm
        if obj.parallelism_type != "spatial" or obj.number_of_sources == 1:
            for propagation_id, shot_ids_in_propagation in enumerate(
                obj.shot_ids_per_propagation
            ):
                if is_owner(_comm, propagation_id):
                    func(obj, **dict(kwargs, shot_ids=shot_ids_in_propagation))
        else:
            # For spatial parallelism: load data directly from named files
            # (no switch_serial_shot needed)
            for snum in range(obj.number_of_sources):
                func(obj, **dict(kwargs, shot_ids=[snum]))

    return wrapper


def is_owner(ens_comm, rank):
    """Determine shot ownership using modulus operator distribution.

    Parameters
    ----------
    ens_comm : Firedrake.ensemble_communicator
        A Firedrake ensemble communicator.
    rank : int
        The rank of the core.

    Returns
    -------
    bool
        True if `rank` owns this shot.
    """
    owner = ens_comm.ensemble_comm.rank == (rank % ens_comm.ensemble_comm.size)
    return owner


def local_propagations(wave) -> list[list[int]]:
    """Return the shots of each propagation this ensemble member runs.

    The same distribution :func:`ensemble_propagator` applies: under spatial
    parallelism with several sources, every source is a propagation of its
    own on the single member; otherwise each member runs the propagations
    it owns.

    Parameters
    ----------
    wave : Wave
        Wave whose shots are distributed.

    Returns
    -------
    list of list of int
        The shots of each propagation, in the order they are run.
    """
    if wave.parallelism_type == "spatial" and wave.number_of_sources > 1:
        return [[snum] for snum in range(wave.number_of_sources)]
    return [
        shots
        for propagation_id, shots in enumerate(wave.shot_ids_per_propagation)
        if is_owner(wave.comm, propagation_id)
    ]


def delete_tmp_files(wave):
    """Delete temporary numpy files associated with a wave object."""
    str_id = f"*{wave.random_id_string}.npy"
    for file in glob.glob(str_id):
        os.remove(file)


def ensemble_propagator(func):
    """Decorate to distribute shots for ensemble parallelism.

    Parameters
    ----------
    func : callable
        The wrapped function that performs the actual propagation operation.
        Expected to accept a :class:`Wave` based object as first argument.

    Returns
    -------
    wrapper : callable
        A decorator function that wraps the original propagator function with
        ensemble parallelism logic.

    Notes
    -----
    Shots named by the caller through ``source_nums`` are propagated as they
    are, on the calling ensemble member alone: which member propagates what
    is then the caller's business, see :func:`local_propagations`.
    """

    def wrapper(*args, **kwargs):
        if kwargs.get("source_nums") is not None:
            return func(*args, **kwargs)
        if args[0].parallelism_type != "spatial" or args[0].number_of_sources == 1:
            shot_ids_per_propagation_list = args[0].shot_ids_per_propagation
            _comm = args[0].comm
            for propagation_id, shot_ids_in_propagation in enumerate(
                shot_ids_per_propagation_list
            ):
                if is_owner(_comm, propagation_id):
                    func(*args, **dict(kwargs, source_nums=shot_ids_in_propagation))
        elif args[0].parallelism_type == "spatial" and args[0].number_of_sources > 1:
            num = args[0].number_of_sources
            starting_time = args[0].current_time
            for snum in range(num):
                args[0].reset_pressure()
                args[0].current_time = starting_time
                func(*args, **dict(kwargs, source_nums=[snum]))
                save_serial_data(args[0], snum)

    return wrapper


def save_serial_data(wave, propagation_id):
    """Save serial forward solution data to NumPy files.

    Parameters
    ----------
    wave : :class:`Wave`
        The wave object containing the forward solution.
    propagation_id : int
        The propagation ID.

    Returns
    -------
    None
    """
    # Only the implemented adjoint stores the wavefield step by step, as a
    # list. There is nothing to save when it was not stored -- the true model
    # runs without storage, and the automated adjoint leaves a single
    # ``Function`` here rather than a list. Test the type rather than the
    # truth value: every UFL object, that ``Function`` included, is
    # unconditionally true, so a truthiness check reaches the loop below and
    # fails trying to iterate a scalar-valued expression.
    if isinstance(wave.forward_solution, (list, tuple)) and wave.forward_solution:
        arrays_list = [obj.dat.data[:] for obj in wave.forward_solution]
        stacked_arrays = np.stack(arrays_list, axis=0)
        np.save(_shot_filename(propagation_id, wave, prefix="tmp_shot"), stacked_arrays)
    np.save(
        _shot_filename(propagation_id, wave, prefix="tmp_rec"),
        wave.forward_solution_receivers,
    )


def ensemble_functional(func):
    """Decorate for functional computation in ensemble parallelism."""

    def wrapper(*args, **kwargs):
        comm = args[0].comm
        if args[0].adjoint_type.name == "AUTOMATED_ADJOINT":
            # pyadjoint needs the annotated Firedrake object, not a numpy scalar
            # produced by the ensemble reduction path below.
            return func(*args, **kwargs)
        if args[0].parallelism_type != "spatial" or args[0].number_of_sources == 1:
            J = func(*args, **kwargs)
            J_total = np.zeros((1))
            J_total[0] += J
            J_total = fire.COMM_WORLD.allreduce(J_total, op=MPI.SUM)
            J_total[0] /= comm.comm.size

        elif args[0].parallelism_type == "spatial" and args[0].number_of_sources > 1:
            evaluation_mode = kwargs.get("evaluation_mode")
            try:
                is_per_timestep = evaluation_mode.name == "PER_TIMESTEP"
            except AttributeError:
                is_per_timestep = False
            if is_per_timestep:
                # PER_TIMESTEP accumulation runs inside a single source's
                # forward solve; the serial-shot loop switches sources outside
                # this call, so ``misfit`` (args[1]) already belongs to the
                # current source. Evaluate it directly instead of indexing a
                # per-source residual list (which is a single-step residual
                # here and would raise IndexError).
                return func(*args, **kwargs)
            residual_list = args[1]
            J_total = np.zeros((1))

            for snum in range(args[0].number_of_sources):
                switch_serial_shot(args[0], snum)
                current_residual = residual_list[snum]
                J = func(args[0], current_residual)
                J_total += J
            J_total[0] /= comm.comm.size

            comm.comm.barrier()

        return J_total[0]

    return wrapper


def ensemble_gradient(func):
    """Decorate to distribute shots for gradient computation in ensemble parallelism."""

    def wrapper(*args, **kwargs):
        comm = args[0].comm
        if args[0].parallelism_type != "spatial" or args[0].number_of_sources == 1:
            shot_ids_per_propagation_list = args[0].shot_ids_per_propagation
            for propagation_id, shot_ids_in_propagation in enumerate(
                shot_ids_per_propagation_list
            ):
                if is_owner(comm, propagation_id):
                    grad = func(*args, **kwargs)
            grad_total = fire.Function(args[0].function_space)

            comm.comm.barrier()
            # The ensemble sums the members' gradients entry by entry.
            check_same_partition(args[0].mesh, comm)
            grad_total = comm.allreduce(grad, grad_total)
            grad_total /= comm.ensemble_comm.size

            return grad_total
        elif args[0].parallelism_type == "spatial" and args[0].number_of_sources > 1:
            num = args[0].number_of_sources
            starting_time = args[0].current_time
            grad_total = fire.Function(args[0].function_space)
            misfit_list = kwargs.get("misfit")

            # Without saved per-shot wavefields, gradient_solve would re-run
            # the forward for every shot inside the loop below and pair the
            # first shot's adjoint with the last shot's wavefield.
            if not all(
                os.path.exists(
                    _shot_filename(snum, args[0], prefix="tmp_shot")
                )
                for snum in range(num)
            ):
                args[0].enable_implemented_adjoint()
                args[0].forward_solve()

            for snum in range(num):
                switch_serial_shot(args[0], snum)
                current_misfit = misfit_list[snum]
                args[0].reset_pressure()
                args[0].current_time = starting_time
                grad = func(
                    *args,
                    **dict(
                        kwargs,
                        misfit=current_misfit,
                    ),
                )
                grad_total += grad

            grad_total /= num
            comm.comm.barrier()

            return grad_total

    return wrapper
