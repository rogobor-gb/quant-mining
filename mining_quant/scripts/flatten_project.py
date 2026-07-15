"""
Flatten project source files to a single directory for LLM context loading.

Copies all .py, .md, and .txt files from the relevant project tree to a flat
target folder. Name collisions are resolved by prepending the immediate parent
folder name (e.g. monthly.py → jobs__monthly.py).

Usage
-----
    python scripts/flatten_project.py [target_dir]

    target_dir defaults to %USERPROFILE%/flatfolders/mine on Windows, or the
    smb://100.65.241.89/Projects/projects-contexts share (mounted at
    /Volumes/Projects/projects-contexts) on macOS.

Included roots
--------------
    src/mining_quant/**          (all source modules)
    config/                      (YAML configs + settings)
    docs/                        (documentation, incl. docs/operations/)
    pyproject.toml, README.md    (root-level docs/config)

Excluded
--------
    tests/, .claude/, .git/, __pycache__, *.egg-info,
    reports/, data/, scripts/ (this file itself)
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path


# ── configuration ────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TARGET_WINDOWS = Path.home() / "flatfolders" / "mine"
DEFAULT_TARGET_MACOS = Path("/Volumes/Projects/projects-contexts/mine")

DEFAULT_TARGET = (
    DEFAULT_TARGET_MACOS if platform.system() == "Darwin" else DEFAULT_TARGET_WINDOWS
)

EXTENSIONS = {".py", ".md", ".txt", ".csv"}

# Roots to walk (relative to PROJECT_ROOT)
INCLUDE_ROOTS = [
    "src/mining_quant",
    "config",
    "docs",
]

# Root-level files to copy directly (by name)
INCLUDE_ROOT_FILES = [
    "pyproject.toml",
    "README.md",
]

# Folder name fragments to skip anywhere in the path
EXCLUDE_FRAGMENTS = {
    ".git",
    ".claude",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "tests",
    "reports",
    "data",
    "scripts",
    ".egg-info",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".idea",
    ".vscode",
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _should_skip(path: Path) -> bool:
    """Return True if any path component is in EXCLUDE_FRAGMENTS."""
    return any(part in EXCLUDE_FRAGMENTS for part in path.parts)


def _target_name(src: Path, existing: set[str]) -> str:
    """
    Build a flat filename. Prepend parent folder if stem collides.

    Parameters
    ----------
    src : Path
        Absolute source path.
    existing : set[str]
        Names already used in the target directory.

    Returns
    -------
    str
        Unique filename for the target directory.
    """
    name = src.name
    if name not in existing:
        return name

    # Collision: prepend immediate parent folder
    candidate = f"{src.parent.name}__{name}"
    if candidate not in existing:
        return candidate

    # Still collides: prepend two parent levels
    grandparent = src.parent.parent.name
    candidate2 = f"{grandparent}__{src.parent.name}__{name}"
    return candidate2


def flatten(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)

    # Clear target so each run is clean
    for old in target.iterdir():
        if old.is_file():
            old.unlink()

    copied: list[tuple[str, str]] = []   # (source_rel, target_name)
    existing_names: set[str] = set()

    def _copy(src: Path) -> None:
        if _should_skip(src.relative_to(PROJECT_ROOT)):
            return
        if src.suffix.lower() not in EXTENSIONS:
            return
        tname = _target_name(src, existing_names)
        existing_names.add(tname)
        shutil.copy2(src, target / tname)
        copied.append((str(src.relative_to(PROJECT_ROOT)), tname))

    # Walk included roots
    for root_rel in INCLUDE_ROOTS:
        root = PROJECT_ROOT / root_rel
        if not root.exists():
            print(f"  [skip] {root_rel} — not found")
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file():
                _copy(f)

    # Root-level files
    for fname in INCLUDE_ROOT_FILES:
        f = PROJECT_ROOT / fname
        if f.exists():
            _copy(f)

    # Print manifest
    print(f"\nFlattened {len(copied)} files to: {target}\n")
    col_w = max(len(r) for r, _ in copied) + 2 if copied else 40
    print(f"  {'SOURCE':<{col_w}} TARGET")
    print(f"  {'-'*col_w} {'-'*40}")
    for src_rel, tname in copied:
        print(f"  {src_rel:<{col_w}} {tname}")


# ── entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TARGET
    flatten(target_dir)
