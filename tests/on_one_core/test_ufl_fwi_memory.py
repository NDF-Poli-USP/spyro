"""Repeated UFL-derived FWI evaluations do not accumulate objects.

An inversion under ``AdjointType.UFL_DERIVED_ADJOINT`` re-runs the forward at
every evaluation, so whatever a forward or a reverse sweep leaves behind is
multiplied by the number of evaluations of the whole inversion. These tests
count the live objects of Firedrake, pyop3, PETSc, pyadjoint and spyro across
evaluations, instead of measuring the process memory, which is too noisy for
CI. They also check that no tape is recorded and that disk checkpoints are
removed.

``pyop3.cache._DeadInstrumentedCache`` is not counted: on Firedrake's main
branch, every pyop3 cache that is freed leaves one of these statistics
records behind for good, whatever spyro does (see the Notes of
:func:`live_objects`).
"""

import gc
from collections import Counter

import pytest
from pyadjoint import annotate_tape, get_working_tape

from spyro.utils.typing import AdjointType
from tests.on_one_core.test_fwi_reduced_functional import (  # noqa: F401
    ALIVE,
    build_inversion,
    current_point,
    run_in_tmp_path,
)

UFL = AdjointType.UFL_DERIVED_ADJOINT

#: Top-level packages whose objects are counted.
PACKAGES = ("firedrake", "pyop2", "pyop3", "petsc4py", "pyadjoint", "spyro", "ufl")

#: Types left out of the count; see :func:`live_objects`.
IGNORED = ("pyop3.cache._DeadInstrumentedCache",)


def live_objects() -> Counter:
    """Count the live objects of the packages of :data:`PACKAGES` by type.

    Returns
    -------
    collections.Counter
        Number of live objects, keyed by the qualified name of their type.

    Notes
    -----
    pyop3, on Firedrake's main branch, keeps a ``_DeadInstrumentedCache`` for
    every cache it has freed, in a module-level list that is never trimmed.
    That growth is Firedrake's and is left out, so that these tests catch
    what spyro holds on to.
    """
    gc.collect()
    counts = Counter()
    for item in gc.get_objects():
        kind = type(item)
        module = getattr(kind, "__module__", None)
        name = getattr(kind, "__qualname__", None)
        if not isinstance(module, str) or not isinstance(name, str):
            continue
        if module.split(".", 1)[0] not in PACKAGES:
            continue
        qualified = f"{module}.{name}"
        if qualified not in IGNORED:
            counts[qualified] += 1
    return counts


@pytest.mark.slow
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"store_forward": False},
        {"checkpointing": True, "snapshots": 4},
        {"checkpointing": True, "snapshots": 4, "storage": "DISK"},
    ],
    ids=["stored", "no-store", "mixed4", "disk4"],
)
def test_ufl_evaluations_do_not_accumulate_objects(
    settings: dict, tmp_path: object
) -> None:
    """Evaluations and derivatives leave the same objects alive every time.

    Parameters
    ----------
    settings : dict
        Settings of the UFL-derived adjoint.
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    fwi = build_inversion(False)
    functional = fwi.reduced_functional(
        adjoint_type=UFL, scratch=str(scratch), **settings
    )
    point = current_point(functional)

    def cycle() -> None:
        """Evaluate the functional and its derivative once, then collect.

        Objects freed with reference cycles linger until a collection runs,
        and how many are left at a given moment depends on when it last ran:
        collecting after every cycle makes the counts comparable.
        """
        functional(point)
        functional.derivative()
        gc.collect()

    # The first cycles fill Firedrake's caches of kernels, spaces and
    # compiled loops, which are bounded.
    for _ in range(5):
        cycle()
    before = live_objects()
    for _ in range(5):
        cycle()
    after = live_objects()
    grown = {
        name: after[name] - before[name] for name in after if after[name] > before[name]
    }
    assert not grown, f"objects accumulated over 5 evaluations: {grown}"
    assert not annotate_tape()
    assert not get_working_tape().get_blocks()
    assert not list(scratch.iterdir()), "disk checkpoints were left behind"


def test_disk_checkpoints_are_removed_with_the_functional(tmp_path: object) -> None:
    """The checkpoints of an evaluation not differentiated do not outlive it.

    An inversion can drop its functional right after an evaluation, as the
    adaptive loop does when it changes meshes: its disk checkpoints must be
    removed then, and not left in the scratch directory for good.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Scratch for disk checkpoints.
    """
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    fwi = build_inversion(False)
    functional = fwi.reduced_functional(
        adjoint_type=UFL,
        checkpointing=True,
        snapshots=4,
        storage="DISK",
        scratch=str(scratch),
    )
    assert list(scratch.iterdir()), "the evaluation keeps its checkpoints"
    ALIVE.remove(fwi)
    del functional, fwi
    gc.collect()
    assert not list(scratch.iterdir()), "disk checkpoints were left behind"
