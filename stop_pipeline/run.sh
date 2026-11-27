#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/settings.sh"
mode="${1:-all}"
args=(--input "$INPUT" --data "$DATA" --camera "${2:-$CAMERA}" --weights "$WEIGHTS"
      --samples "$SAMPLES" --fps "$FPS" --device "$DEVICE" --runs "$RUNS")
if [[ "$PREVIEW" == 1 ]]; then args+=(--preview); fi
cd "$HERE"
exec "$PYTHON" "$HERE/camera_batch.py" "$mode" "${args[@]}"
