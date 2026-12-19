#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
set -a; source "$HOME/.dotfiles/zsh/.zshscrt"; set +a

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"
exec "$REPO_DIR/.venv/bin/python" "$SCRIPT_DIR/ibkr_bot_supervise.py" "$@"
