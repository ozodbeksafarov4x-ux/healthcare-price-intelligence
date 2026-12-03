#!/usr/bin/env bash
# Launcher for the model experiment grid. Kept as a file so that killing or
# polling the job does not pattern-match the invoking shell's own command line.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -m src.models.experiments
