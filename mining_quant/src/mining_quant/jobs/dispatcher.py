"""
Central daily dispatcher — single Windows Task Scheduler entry point.

Replaces the four separate Task Scheduler entries in Appendix B with one:

    schtasks /Create /SC DAILY ^
      /TN "MiningQuant\\Dispatcher" ^
      /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\\Scripts\\python.exe -m mining_quant.jobs.dispatcher > logs\\dispatcher_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" ^
      /ST 05:15 /RL HIGHEST

where ``%PROJECT_ROOT%`` is the absolute path to this project's root
directory (see ``docs/operations/scheduler_setup.md``).

Scheduling logic
----------------
  daily    : always (the job itself exits on non-business days)
  weekly   : Sunday only
  monthly  : days 1–7 of any month (job self-gates to first business day)
  quarterly: 15th of Jan / Apr / Jul / Oct

Emails are sent per-job by ``_common.run_job → _send_email``; the dispatcher
itself does not duplicate them.

Invocation::

    python -m mining_quant.jobs.dispatcher [--dry-run]
    python -m mining_quant.jobs.dispatcher --jobs daily,weekly
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import sys
from typing import Final

# Ordered sequence: jobs that depend on earlier results run later.
_ALL_JOBS: Final[list[tuple[str, str]]] = [
    ("daily",     "mining_quant.jobs.daily"),
    ("weekly",    "mining_quant.jobs.weekly"),
    ("monthly",   "mining_quant.jobs.monthly"),
    ("quarterly", "mining_quant.jobs.quarterly"),
]


def _jobs_for_date(d: datetime.date) -> list[str]:
    """Return the list of job names that should run on date ``d``.

    Parameters
    ----------
    d : datetime.date

    Returns
    -------
    list[str]
        Subset of {daily, weekly, monthly, quarterly} to run today.
    """
    jobs: list[str] = ["daily"]
    if d.weekday() == 6:                         # Sunday
        jobs.append("weekly")
    if 1 <= d.day <= 7:                          # 1st–7th; job self-gates to first biz day
        jobs.append("monthly")
    if d.day == 15 and d.month in (1, 4, 7, 10): # quarterly trigger day
        jobs.append("quarterly")
    return jobs


def _run_job(name: str, module_path: str) -> int:
    """Import and call ``main()`` for one job module.

    Parameters
    ----------
    name : str
        Human-readable label (used in log output).
    module_path : str
        Dotted module path, e.g. ``mining_quant.jobs.daily``.

    Returns
    -------
    int
        0 on success, non-zero on failure (mirrors the job's own exit code).
    """
    try:
        mod = importlib.import_module(module_path)
    except ImportError as exc:
        print(f"[dispatcher] ERROR importing {module_path}: {exc}", file=sys.stderr)
        return 1

    main_fn = getattr(mod, "main", None)
    if main_fn is None:
        print(f"[dispatcher] ERROR: {module_path} has no main()", file=sys.stderr)
        return 1

    try:
        return int(main_fn())
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception as exc:  # pragma: no cover
        print(f"[dispatcher] UNHANDLED exception in {name}: {exc}", file=sys.stderr)
        return 1


def main(
    dry_run: bool = False,
    force_jobs: list[str] | None = None,
) -> int:
    """Dispatcher entry point.

    Parameters
    ----------
    dry_run : bool
        If True, print what would run but do not execute.
    force_jobs : list[str] or None
        Override date logic and run exactly these job names.

    Returns
    -------
    int
        Maximum exit code from all jobs (0 if all succeeded).
    """
    today = datetime.date.today()
    job_names_to_run = force_jobs if force_jobs is not None else _jobs_for_date(today)

    job_map = {name: path for name, path in _ALL_JOBS}
    valid_jobs = [(n, job_map[n]) for n in job_names_to_run if n in job_map]
    unknown    = [n for n in job_names_to_run if n not in job_map]

    if unknown:
        print(f"[dispatcher] WARNING: unknown job names: {unknown}", file=sys.stderr)

    label = ", ".join(n for n, _ in valid_jobs) or "(none)"
    print(f"[dispatcher] {today} — scheduled: {label}")

    if dry_run:
        print("[dispatcher] --dry-run mode: skipping execution.")
        return 0

    exit_codes: list[int] = []
    for name, path in valid_jobs:
        print(f"[dispatcher] ── starting {name} ──")
        code = _run_job(name, path)
        status = "OK" if code == 0 else f"FAILED (code={code})"
        print(f"[dispatcher] ── {name}: {status} ──")
        exit_codes.append(code)

    worst = max(exit_codes, default=0)
    overall = "ALL OK" if worst == 0 else f"SOME FAILURES (worst code={worst})"
    print(f"[dispatcher] done — {overall}")
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mining Quant daily dispatcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print which jobs would run without executing them.",
    )
    parser.add_argument(
        "--jobs",
        metavar="JOB1,JOB2",
        help=(
            "Comma-separated list of jobs to force-run, ignoring the date logic. "
            "Valid: daily, weekly, monthly, quarterly."
        ),
    )
    args = parser.parse_args()
    force = [j.strip() for j in args.jobs.split(",")] if args.jobs else None
    sys.exit(main(dry_run=args.dry_run, force_jobs=force))
