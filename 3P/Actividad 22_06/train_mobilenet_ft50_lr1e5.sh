#!/usr/bin/env bash
# Ejecuta MobileNetV2 con 50 capas de fine tuning y learning rate 1e-5.
# Esta configuracion se conserva como referencia por sus buenos resultados.
set -eo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_ft50_lr1e5}"
export RUN_ID
export FINE_TUNE_LAYERS="${FINE_TUNE_LAYERS:-50}"
export FINE_TUNE_EPOCHS="${FINE_TUNE_EPOCHS:-40}"
export FINE_TUNE_LR="${FINE_TUNE_LR:-1e-5}"
export AUTO_SYNC_WINDOWS="${AUTO_SYNC_WINDOWS:-1}"

mkdir -p ejecuciones_logs

LOG_FILE="${LOG_FILE:-$PWD/ejecuciones_logs/current_mobilenet_training.log}"
PID_FILE="$PWD/ejecuciones_logs/current_mobilenet_training.pid"
RUN_ID_FILE="$PWD/ejecuciones_logs/current_mobilenet_training_run_id.txt"

echo "$$" > "$PID_FILE"
echo "$RUN_ID" > "$RUN_ID_FILE"

{
  echo "RUN_ID=$RUN_ID"
  echo "FINE_TUNE_LAYERS=$FINE_TUNE_LAYERS"
  echo "FINE_TUNE_EPOCHS=$FINE_TUNE_EPOCHS"
  echo "FINE_TUNE_LR=$FINE_TUNE_LR"
  echo "AUTO_SYNC_WINDOWS=$AUTO_SYNC_WINDOWS"
  echo
} > "$LOG_FILE"

exec >> "$LOG_FILE" 2>&1
python3 -u tensorflow8_mobilenet.py
