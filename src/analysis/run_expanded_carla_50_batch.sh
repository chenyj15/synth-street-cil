#!/usr/bin/env bash
set -uo pipefail

CHECKPOINT="$HOME/cil_pipeline_fixed/training_runs/expanded_carla_continue_lr1e5_seed20261013/best_model.pth"
SCENE_FILE="$HOME/alpasim_scene_list_50.txt"
RUNNER="$HOME/cil_alpasim_adapter/run_cil_alpasim.sh"

BATCH_ROOT="$HOME/alpasim_batch50_expanded_20261029"
STATUS_FILE="$BATCH_ROOT/status.tsv"

mkdir -p "$BATCH_ROOT"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint missing: $CHECKPOINT" >&2
  exit 1
fi

if [[ ! -f "$SCENE_FILE" ]]; then
  echo "Scene list missing: $SCENE_FILE" >&2
  exit 1
fi

if [[ ! -x "$RUNNER" ]]; then
  echo "Runner missing or not executable: $RUNNER" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set." >&2
  exit 1
fi

SCENE_COUNT="$(
  grep -cve '^[[:space:]]*$' "$SCENE_FILE"
)"

if [[ "$SCENE_COUNT" -ne 50 ]]; then
  echo "Expected 50 scenes, found $SCENE_COUNT" >&2
  exit 1
fi

if [[ ! -f "$STATUS_FILE" ]]; then
  printf 'utc_time\tscene\tlabel\tstatus\n' \
    > "$STATUS_FILE"
fi

index=0

while IFS= read -r scene; do
  [[ -n "$scene" ]] || continue

  index=$((index + 1))
  number="$(printf '%02d' "$index")"

  prefix="expanded_carla_best_benchmark50_s${number}_20261029"
  completed_dir=""

  shopt -s nullglob

  for candidate in "$HOME"/alpasim_runs/cil_"${prefix}"*; do
    if find "$candidate/sim" \
      -type f \
      -path '*/aggregate/metrics_results.txt' \
      -print -quit 2>/dev/null \
      | grep -q .
    then
      completed_dir="$candidate"
      break
    fi
  done

  shopt -u nullglob

  if [[ -n "$completed_dir" ]]; then
    echo "[$index/$SCENE_COUNT] SKIP completed: $scene"

    printf '%s\t%s\t%s\tSKIPPED_COMPLETE\n' \
      "$(date -u +%FT%TZ)" \
      "$scene" \
      "$(basename "$completed_dir")" \
      >> "$STATUS_FILE"

    continue
  fi

  label="$prefix"
  retry=1

  while [[ -e "$HOME/alpasim_runs/cil_${label}" ]]; do
    label="${prefix}_retry${retry}"
    retry=$((retry + 1))
  done

  free_gb="$(
    df -Pk "$HOME" \
    | awk 'NR == 2 {print int($4 / 1024 / 1024)}'
  )"

  if (( free_gb < 60 )); then
    echo "STOP: only ${free_gb} GB free; at least 60 GB required."

    printf '%s\t%s\t%s\tSTOPPED_LOW_DISK\n' \
      "$(date -u +%FT%TZ)" \
      "$scene" \
      "$label" \
      >> "$STATUS_FILE"

    exit 1
  fi

  log="$BATCH_ROOT/${label}.log"

  echo
  echo "[$index/$SCENE_COUNT] START expanded_carla"
  echo "Scene: $scene"
  echo "Label: $label"
  echo "Free disk: ${free_gb} GB"
  echo "Started: $(date -u +%FT%TZ)"

  if "$RUNNER" \
    "$CHECKPOINT" \
    "$label" \
    "$scene" \
    > "$log" 2>&1
  then
    run_dir="$HOME/alpasim_runs/cil_${label}"

    if grep -q 'Alpasim finished' "$log" &&
       find "$run_dir/sim" \
         -type f \
         -path '*/aggregate/metrics_results.txt' \
         -print -quit 2>/dev/null \
         | grep -q .
    then
      echo "[$index/$SCENE_COUNT] SUCCESS: $scene"

      printf '%s\t%s\t%s\tSUCCESS\n' \
        "$(date -u +%FT%TZ)" \
        "$scene" \
        "$label" \
        >> "$STATUS_FILE"
    else
      echo "[$index/$SCENE_COUNT] INCOMPLETE: $scene"

      printf '%s\t%s\t%s\tINCOMPLETE\n' \
        "$(date -u +%FT%TZ)" \
        "$scene" \
        "$label" \
        >> "$STATUS_FILE"
    fi
  else
    echo "[$index/$SCENE_COUNT] FAILED: $scene"

    printf '%s\t%s\t%s\tFAILED\n' \
      "$(date -u +%FT%TZ)" \
      "$scene" \
      "$label" \
      >> "$STATUS_FILE"

    grep -Ei \
      'error|traceback|failed|exited with code|cuda|deadline' \
      "$log" \
      | tail -n 30 || true
  fi

  echo "Finished: $(date -u +%FT%TZ)"

done < "$SCENE_FILE"

echo
echo "EXPANDED CARLA 50-SCENE BATCH FINISHED"
echo "Status file: $STATUS_FILE"

touch "$BATCH_ROOT/BATCH_FINISHED"
