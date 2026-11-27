#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUNS="${RUNS:-$HERE/data/zone_previews}"
exec bash "$HERE/run.sh" zone-previews "${@}"
