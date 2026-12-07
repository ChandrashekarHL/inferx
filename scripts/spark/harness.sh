#!/usr/bin/env bash
# Run a harness module from the deployed repo with INFERX's own Python environment.
#   harness.sh <module> [args...]      e.g. harness.sh inferx.harness.tiers --repo ... --out ...
# Made for `run-job start <name> -- bash ~/inferx/scripts/harness.sh ...` (arguments, not env vars).
set -euo pipefail
cd "$HOME/inferx/repo"
exec "$HOME/inferx/.venv/bin/python" -m "$@"
