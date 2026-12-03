#!/usr/bin/env python3
"""Locate the four raw source files and copy them into ``data/raw/``.

    python setup_data.py

The raw scrape is deliberately excluded from the repository (see the "Data
availability" section of the README), so a fresh checkout has an empty
``data/raw/``. This script finds the files wherever they already live on the
machine and copies them in, rather than requiring them to be moved by hand.

Search order:

1. any directory named on the command line;
2. a few conventional locations relative to the project;
3. a bounded walk of the project's parent directories.

Copies are made, never moves: the originals stay where they are, and files
already present in ``data/raw/`` are left alone unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

#: The exact filenames src/config.py expects.
REQUIRED = [
    "med24_services_22_08_2026_13_16.csv",
    "mtm_narxnoma_14_07_2026_17_49.xlsx",
    "bmtm_narxnoma_21_08_2026_15_24.xlsx",
    "vitros_results_21_08_2026_14_58.xlsx",
]

#: Directories worth checking before falling back to a walk.
HINTS = [
    PROJECT_ROOT.parent / "med24 (2)" / "med24",
    PROJECT_ROOT.parent / "med24" ,
    PROJECT_ROOT.parent,
    Path.home() / "Desktop" / "med24 (2)" / "med24",
    Path.home() / "Downloads",
]

#: Directories never worth walking into.
SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache",
    "AppData", "Windows", "Program Files", "Program Files (x86)",
    "$RECYCLE.BIN", "System Volume Information",
}

MAX_WALK_DEPTH = 4


def find_in(directory: Path, wanted: set[str]) -> dict[str, Path]:
    """Shallow lookup of ``wanted`` filenames directly inside ``directory``."""
    found: dict[str, Path] = {}
    if not directory.is_dir():
        return found
    try:
        for entry in directory.iterdir():
            if entry.is_file() and entry.name in wanted:
                found[entry.name] = entry
    except (PermissionError, OSError):
        pass
    return found


def walk_for(root: Path, wanted: set[str], max_depth: int = MAX_WALK_DEPTH) -> dict[str, Path]:
    """Bounded breadth-first search under ``root`` for the wanted filenames."""
    found: dict[str, Path] = {}
    frontier = [(root, 0)]
    while frontier and len(found) < len(wanted):
        directory, depth = frontier.pop(0)
        found.update({k: v for k, v in find_in(directory, wanted).items()
                      if k not in found})
        if depth >= max_depth:
            continue
        try:
            for entry in directory.iterdir():
                if entry.is_dir() and entry.name not in SKIP_DIRS \
                        and not entry.name.startswith("."):
                    frontier.append((entry, depth + 1))
        except (PermissionError, OSError):
            continue
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("search_dirs", nargs="*", type=Path,
                    help="extra directories to search first")
    ap.add_argument("--force", action="store_true",
                    help="overwrite files already present in data/raw/")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    present = {name for name in REQUIRED if (RAW_DIR / name).exists()}
    if present and not args.force:
        print(f"Already in data/raw/: {len(present)}/{len(REQUIRED)}")
        for name in sorted(present):
            print(f"  ok  {name}")

    missing = {name for name in REQUIRED if name not in present or args.force}
    if not missing:
        print("\nAll four raw files are in place. Next:\n"
              "  python -m src.cleaning.pipeline\n"
              "  python -m src.matching.pipeline")
        return 0

    print(f"\nLooking for {len(missing)} file(s)...")
    found: dict[str, Path] = {}
    for hint in [*args.search_dirs, *HINTS]:
        found.update({k: v for k, v in find_in(hint, missing).items()
                      if k not in found})
    still = missing - set(found)
    if still:
        print(f"  not in the usual places; searching under {PROJECT_ROOT.parent}...")
        found.update({k: v for k, v in walk_for(PROJECT_ROOT.parent, still).items()
                      if k not in found})

    copied = 0
    for name in sorted(missing):
        source = found.get(name)
        if source is None:
            print(f"  MISSING  {name}")
            continue
        shutil.copy2(source, RAW_DIR / name)
        size_mb = (RAW_DIR / name).stat().st_size / 1e6
        print(f"  copied   {name}  ({size_mb:.1f} MB)  <- {source.parent}")
        copied += 1

    still_missing = [n for n in REQUIRED if not (RAW_DIR / n).exists()]
    if still_missing:
        print("\nCould not find:")
        for name in still_missing:
            print(f"  {name}")
        print("\nPass the folder holding them explicitly, e.g.:\n"
              '  python setup_data.py "path/to/med24"')
        return 1

    print(f"\nAll four raw files are in place ({copied} copied). Next:\n"
          "  python -m src.cleaning.pipeline\n"
          "  python -m src.matching.pipeline\n"
          "  streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
