# Paths supplied through the environment should be absolute.
INPUT="${INPUT:-$HERE/../videos}"
DATA="${DATA:-$HERE/data}"
RUNS="${RUNS:-$DATA/runs_local}"
PYTHON="${PYTHON:-$HERE/../.venv/bin/python}"
if [[ "$PYTHON" == "$HERE/../.venv/bin/python" && ! -x "$PYTHON" ]]; then PYTHON=python3; fi
WEIGHTS="${WEIGHTS:-yolo11l.pt}"
FPS="${FPS:-1}"
DEVICE="${DEVICE:-0}"
SAMPLES="${SAMPLES:-4}"
PREVIEW="${PREVIEW:-0}"
CAMERA="${CAMERA:-}"
export POLZA_MODEL="${POLZA_MODEL:-}"
export POLZA_BASE_URL="${POLZA_BASE_URL:-https://polza.ai/api/v1}"
