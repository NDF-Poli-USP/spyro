"""Utilities for computational cost estimations."""

from numpy import savetxt
from os import getcwd
from time import perf_counter  # For runtime
from tracemalloc import get_traced_memory, start, stop  # For memory usage
from spyro.mpi.spyro_mpi import SpyroEnsemble


def comp_cost(
    flag: str,
    tRef: float | None = None,
    user_name: str | None = None,
    save_time: bool = True,
    track_memory: bool = True,
) -> float | None:
    """Estimate runtime and used memory and save them to a *.txt file.

    Parameters
    ----------
    flag : `str`
        Flag to indicate the action to be performed: "tini" to start the timer
        and "tfin" to finish the timer and print the results.
    tRef : `float`, optional
        Reference time in seconds returned by the "tini" call. Required if `flag`
        is "tfin". Default is `None`.
    user_name : `str`, optional
        User name or path prefix to save the computational cost data. Default is
        `None`, which saves the data in the current working directory.
    save_time : `bool`, optional
        Option to save the computational cost data to a file. Default is `True`.
    track_memory : `bool`, optional
        If `True`, the used memory between the "tini" and "tfin" calls is traced
        with `tracemalloc`, printed and saved. If `False`, only the runtime is
        measured and `tracemalloc` is not used. Pass the same value to both
        calls. Default is `True`.

    Returns
    -------
    tRef : `float` or `None`
        Reference time in seconds if `flag` is "tini", otherwise `None`.

    Notes
    -----
    With ``track_memory=True``, this function must not be used in a nested way,
    that is, a "tini"/"tfin" pair must not run between the "tini" and "tfin"
    calls of another one. There is a single `tracemalloc` trace per process:
    "tini" starts it and "tfin" stops it, which erases the trace of the outer
    measurement, whose memory report is then wrong. Code that may run inside
    another measurement, such as a spyro method, must use
    ``track_memory=False``. The traced memory only includes the memory allocated
    by Python, not by compiled libraries such as PETSc or SLEPc.
    """

    if flag == 'tini':
        # Start memory usage
        if track_memory:
            start()

        # Reference time. Don't move this line!
        tRef = perf_counter()

        return tRef

    elif flag == 'tfin':

        # Separation format
        hifem_draw = 62

        # Total time
        SpyroEnsemble.print('\n' + hifem_draw * '-')
        SpyroEnsemble.print(
            "Estimating Runtime and Used Memory"
            if track_memory
            else "Estimating Runtime"
        )
        tTotal = perf_counter() - tRef
        val_time = [tTotal, tTotal/60, tTotal/3600]
        cad_time = 'Runtime: (s):{:3.3f}, (m):{:3.3f}, (h):{:3.3f}'
        SpyroEnsemble.print(cad_time.format(*val_time))

        # Memory usage
        val_memo = []
        if track_memory:
            curr, peak = get_traced_memory()
            val_memo = [curr / 1024**2, peak / 1024**2]
            cad_memo = "Used Memory: Current (MB):{:3.3f}, Peak (MB):{:3.3f}"
            SpyroEnsemble.print(cad_memo.format(*val_memo))
            stop()
        SpyroEnsemble.print(hifem_draw * '-' + '\n')

        # Save file for resource usage
        if save_time:
            file_name = 'cost.txt'
            path_file = getcwd() + "/" if user_name is None else user_name
            path_cost = path_file + file_name
            savetxt(path_cost, (*val_time, *val_memo), delimiter='\t')
