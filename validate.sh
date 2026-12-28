#!/usr/bin/env bash
# validate.sh — run the project's static checks (ruff lint + format check).
#
# Usage:
#   ./validate.sh         check only (what CI runs)
#   ./validate.sh --fix   apply safe lint fixes and reformat, then check
set -euo pipefail

cd "$(dirname "$0")"

# Only the dev group is installed: the runtime deps (mlx-whisper) are macOS-only
# and not needed for linting, so this also runs on Linux CI runners.
ruff=(uv run --only-group dev ruff)

if [ "${1:-}" = "--fix" ]; then
    # Apply what can be fixed, then fall through to report anything left.
    "${ruff[@]}" check --fix --exit-zero --quiet .
    "${ruff[@]}" format --quiet .
fi

"${ruff[@]}" check .
"${ruff[@]}" format --check .

echo "validate.sh: all checks passed."
