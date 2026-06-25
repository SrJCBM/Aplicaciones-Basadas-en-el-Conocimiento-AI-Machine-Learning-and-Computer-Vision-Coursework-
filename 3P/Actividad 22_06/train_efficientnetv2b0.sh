#!/usr/bin/env bash
# Ejecuta EfficientNetV2B0 con parametros conservadores de memoria.
# Revisa ejecuciones_logs/current_efficientnetv2_training.log mientras corre.
set -eo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_efficientnetv2b0}"
export RUN_ID
export EPOCHS="${EPOCHS:-40}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export FINE_TUNE_LAYERS="${FINE_TUNE_LAYERS:-60}"
export FINE_TUNE_EPOCHS="${FINE_TUNE_EPOCHS:-35}"
export FINE_TUNE_LR="${FINE_TUNE_LR:-8e-6}"
export AUTO_SYNC_WINDOWS="${AUTO_SYNC_WINDOWS:-1}"

mkdir -p ejecuciones_logs

LOG_FILE="${LOG_FILE:-$PWD/ejecuciones_logs/current_efficientnetv2_training.log}"
PID_FILE="$PWD/ejecuciones_logs/current_efficientnetv2_training.pid"
RUN_ID_FILE="$PWD/ejecuciones_logs/current_efficientnetv2_training_run_id.txt"

echo "$$" > "$PID_FILE"
echo "$RUN_ID" > "$RUN_ID_FILE"

{
  echo "RUN_ID=$RUN_ID"
  echo "EPOCHS=$EPOCHS"
  echo "BATCH_SIZE=$BATCH_SIZE"
  echo "FINE_TUNE_LAYERS=$FINE_TUNE_LAYERS"
  echo "FINE_TUNE_EPOCHS=$FINE_TUNE_EPOCHS"
  echo "FINE_TUNE_LR=$FINE_TUNE_LR"
  echo "AUTO_SYNC_WINDOWS=$AUTO_SYNC_WINDOWS"
  echo
} > "$LOG_FILE"

exec >> "$LOG_FILE" 2>&1
python3 -u tensorflow8_efficientnetv2.py
