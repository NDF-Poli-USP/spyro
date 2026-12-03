"""Compare per-test outcomes between two fd_compare/<label>/ log folders.

Usage: python3 fd_compare/compare.py fd_compare/2025.4.1 fd_compare/2025.4.2
"""

import re
import sys
from pathlib import Path

# Worst outcome across MPI ranks wins.
SEVERITY = {"FAILED": 5, "ERROR": 4, "XPASS": 3, "PASSED": 2, "XFAIL": 1, "SKIPPED": 0}
# Test ids may contain spaces (parametrize ids); FAILED/XFAIL lines end in " - msg".
RESULT = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS) (.+?)(?: - .*)?$")
SKIP = re.compile(r"^SKIPPED \[\d+\] (\S+?):? ")
SUMMARY = re.compile(r"^=+ (.* in [\d.]+s.*?) =+$")


def parse(folder: Path) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """Collect outcomes per (log, test id) and the pytest summary line per log.

    Parameters
    ----------
    folder : Path
        Folder holding the ``*.log`` files written by ``run_all.sh``.

    Returns
    -------
    tuple[dict[tuple[str, str], str], dict[str, str]]
        Outcome keyed by (log name, test id), and summary line keyed by log name.
    """
    outcomes: dict[tuple[str, str], str] = {}
    summaries: dict[str, str] = {}
    for log in sorted(folder.glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            if m := RESULT.match(line):
                outcome, test = m.groups()
            elif m := SKIP.match(line):
                outcome, test = "SKIPPED", m.group(1)
            else:
                if (m := SUMMARY.match(line)) and log.stem not in summaries:
                    summaries[log.stem] = m.group(1)
                continue
            key = (log.stem, test)
            if SEVERITY[outcome] >= SEVERITY.get(outcomes.get(key, ""), -1):
                outcomes[key] = outcome
    return outcomes, summaries


def main(old_dir: str, new_dir: str) -> None:
    """Print a per-test comparison of two runs.

    Parameters
    ----------
    old_dir : str
        Baseline run folder.
    new_dir : str
        Candidate run folder.
    """
    old, old_sum = parse(Path(old_dir))
    new, new_sum = parse(Path(new_dir))
    print(f"baseline:  {old_dir}\ncandidate: {new_dir}\n\n## Per-log summaries")
    for log in sorted(old_sum.keys() | new_sum.keys()):
        print(f"{log}\n  old: {old_sum.get(log, '-')}\n  new: {new_sum.get(log, '-')}")
    common = old.keys() & new.keys()
    changed = sorted(k for k in common if old[k] != new[k])
    print(f"\n## Tests: {len(common) - len(changed)} same, {len(changed)} changed")
    for log, test in changed:
        print(f"  {old[(log, test)]:>8} -> {new[(log, test)]:<8} [{log}] {test}")
    for label, keys in (
        ("only in baseline", old.keys() - new.keys()),
        ("only in candidate", new.keys() - old.keys()),
    ):
        print(f"\n## {len(keys)} {label}")
        for log, test in sorted(keys):
            print(f"  [{log}] {test}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
