#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 CHECKPOINT LABEL [SCENE_ID]" >&2
  exit 2
fi

CHECKPOINT="$(readlink -f "$1")"
LABEL="$2"
SCENE_ID="${3:-clipgt-02eadd92-02f1-46d8-86fe-a9e338fed0b6}"
ALPASIM_REPO="${ALPASIM_REPO:-$HOME/software/alpasim-v2026.5}"
ADAPTER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ROOT="$HOME/alpasim_runs/cil_${LABEL}"
SIM_ROOT="$RUN_ROOT/sim"
DRIVER_OUTPUT="$RUN_ROOT/driver_output"
DRIVER_LOG="$RUN_ROOT/driver.log"
DRIVER_PID_FILE="$RUN_ROOT/driver.pid"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi
if [[ ! -d "$ALPASIM_REPO" ]]; then
  echo "AlphaSim repository not found: $ALPASIM_REPO" >&2
  exit 1
fi
if [[ -e "$RUN_ROOT" ]]; then
  echo "Run directory already exists; choose a new LABEL: $RUN_ROOT" >&2
  exit 1
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set in this shell." >&2
  exit 1
fi
if ss -ltn | awk '{print $4}' | grep -q ':6789$'; then
  echo "Port 6789 is already in use. Stop the old external driver first." >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
mkdir -p "$DRIVER_OUTPUT"

driver_pid=""
cleanup() {
  if [[ -n "$driver_pid" ]] && kill -0 "$driver_pid" 2>/dev/null; then
    kill "$driver_pid" 2>/dev/null || true
    wait "$driver_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$ALPASIM_REPO"

env -u LD_LIBRARY_PATH \
  uv run --project "$ALPASIM_REPO/src/driver" \
  --with-editable "$ADAPTER_ROOT" \
  python -m alpasim_driver.main \
  --config-path="$ADAPTER_ROOT/configs" \
  --config-name=cil \
  "model.checkpoint_path=$CHECKPOINT" \
  "output_dir=$DRIVER_OUTPUT" \
  >"$DRIVER_LOG" 2>&1 &

driver_pid=$!
echo "$driver_pid" >"$DRIVER_PID_FILE"

ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$driver_pid" 2>/dev/null; then
    echo "External CIL driver exited before becoming ready." >&2
    tail -n 80 "$DRIVER_LOG" >&2
    exit 1
  fi
  if ss -ltn | awk '{print $4}' | grep -q ':6789$'; then
    ready=1
    break
  fi
  sleep 1
done

if [[ "$ready" -ne 1 ]]; then
  echo "Timed out waiting for external CIL driver on port 6789." >&2
  tail -n 80 "$DRIVER_LOG" >&2
  exit 1
fi

echo "External CIL driver ready: $LABEL"
echo "Checkpoint: $CHECKPOINT"
echo "Scene: $SCENE_ID"

uv run alpasim_wizard \
  deploy=local \
  topology=1gpu \
  driver=manual \
  driver_source=external_static \
  wizard.debug_flags.use_localhost=true \
  "wizard.log_dir=$SIM_ROOT" \
  "scenes.scene_ids=[$SCENE_ID]"

echo "CIL AlphaSim run complete: $RUN_ROOT"
find "$SIM_ROOT" -type f \
  \( -name 'metrics_results.txt' -o -name 'metrics_results.png' -o -name '*.mp4' \) \
  -print

