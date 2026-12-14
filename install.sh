#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1. Installing apex CLI -> ~/.local/bin/apex ==="
mkdir -p "$HOME/.local/bin"
chmod +x "$ROOT_DIR/engine/apex_cli.py"
ln -sf "$ROOT_DIR/engine/apex_cli.py" "$HOME/.local/bin/apex"

echo "=== 2. Running ascend-apex unit tests ==="
PYTHONPATH="$ROOT_DIR/engine" python3 -m unittest discover -s "$ROOT_DIR/engine/tests" -v

echo "=== 3. Syncing minimal Pi & Claude Code rules ==="
mkdir -p "$HOME/.pi/agent" "$HOME/.claude/rules"
cp "$ROOT_DIR/rules/AGENTS.md" "$HOME/.pi/agent/AGENTS.md"
cp "$ROOT_DIR/rules/ascend-rag.md" "$HOME/.claude/rules/ascend-rag.md"

echo "=== DONE! Verify with: apex status --check-nb ==="
