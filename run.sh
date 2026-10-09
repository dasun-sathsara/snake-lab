#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")" && pwd)"
home_root="$(cd "$project_dir/../.." && pwd)"
export SNAKE_RL_RUNTIME_DIR="${SNAKE_RL_RUNTIME_DIR:-$home_root/playground/snake-rl-runtime}"
export SNAKE_RL_DATA_DIR="${SNAKE_RL_DATA_DIR:-$home_root/data/snake-rl}"
export UV_PROJECT_ENVIRONMENT="$SNAKE_RL_RUNTIME_DIR/.venv"
export PYTHONDONTWRITEBYTECODE=1
export RUFF_CACHE_DIR="$SNAKE_RL_RUNTIME_DIR/ruff-cache"
mkdir -p "$SNAKE_RL_RUNTIME_DIR/frontend" "$SNAKE_RL_DATA_DIR"
cd "$project_dir"

setup_frontend() {
  if ! command -v npm >/dev/null 2>&1; then
    printf 'npm is required for the UI. Install Node.js with npm, then run ./run.sh again.\n' >&2
    exit 1
  fi
  cp package.json package-lock.json "$SNAKE_RL_RUNTIME_DIR/frontend/"
  npm ci --prefix "$SNAKE_RL_RUNTIME_DIR/frontend" --no-audit --no-fund
}

case "${1:-start}" in
  setup)
    uv sync --locked
    setup_frontend
    ;;
  start)
    # Python is restored by uv; restore missing or outdated UI dependencies too.
    frontend_dir="$SNAKE_RL_RUNTIME_DIR/frontend"
    if [[ ! -f "$frontend_dir/node_modules/@awesome.me/webawesome/dist-cdn/components/button/button.js" ]] ||
       [[ ! -f "$frontend_dir/node_modules/@awesome.me/webawesome/dist-cdn/styles/themes/default.css" ]] ||
       [[ ! -f "$frontend_dir/node_modules/chart.js/dist/chart.umd.js" ]] ||
       ! cmp -s package.json "$frontend_dir/package.json" ||
       ! cmp -s package-lock.json "$frontend_dir/package-lock.json"; then
      printf 'Installing UI dependencies...\n'
      setup_frontend
    fi
    exec uv run --locked uvicorn snake_rl.server:app --host 127.0.0.1 --port "${PORT:-8766}" --no-access-log
    ;;
  check)
    uv run --locked ruff check .
    uv run --locked ruff format --check .
    for source in src/snake_rl/web/*.js; do node --check "$source"; done
    ;;
  train|evaluate)
    command="$1"
    shift
    exec uv run --locked python -m "snake_rl.$command" "$@"
    ;;
  *)
    printf 'Usage: ./run.sh {setup|start|check|train|evaluate}\n' >&2
    exit 2
    ;;
esac
