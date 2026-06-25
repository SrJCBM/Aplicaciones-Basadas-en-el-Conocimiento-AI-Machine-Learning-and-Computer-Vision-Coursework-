#!/usr/bin/env bash
# Ejecuta una corrida completa de EfficientNetB0 y redirige la salida a log.
# Las variables exportadas permiten repetir el experimento sin editar Python.
set -eo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_efficientnetb0}"
export RUN_ID
export EPOCHS="${EPOCHS:-45}"
export BATCH_SIZE="${BATCH_SIZE:-24}"
export FINE_TUNE_LAYERS="${FINE_TUNE_LAYERS:-50}"
export FINE_TUNE_EPOCHS="${FINE_TUNE_EPOCHS:-35}"
export FINE_TUNE_LR="${FINE_TUNE_LR:-1e-5}"
export AUTO_SYNC_WINDOWS="${AUTO_SYNC_WINDOWS:-1}"

mkdir -p ejecuciones_logs

LOG_FILE="${LOG_FILE:-$PWD/ejecuciones_logs/current_efficientnet_training.log}"
PID_FILE="$PWD/ejecuciones_logs/current_efficientnet_training.pid"
RUN_ID_FILE="$PWD/ejecuciones_logs/current_efficientnet_training_run_id.txt"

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
python3 -u tensorflow8_efficientnet.py
