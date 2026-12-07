#!/bin/sh
# Print the per-head tracker usage and the committed scoreboard (stdlib Python only, no GPU, no data).
set -e
cd "$(dirname "$0")/.."
python3 src/multihead/head_tracker.py --help
echo
sed -n 1,60p docs/head_scoreboard.md
