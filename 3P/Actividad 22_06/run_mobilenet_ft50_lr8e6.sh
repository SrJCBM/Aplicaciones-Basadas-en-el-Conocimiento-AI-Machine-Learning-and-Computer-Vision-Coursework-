#!/usr/bin/env bash
# Lanza MobileNetV2 en segundo plano con 50 capas descongeladas y lr 8e-6.
# Guarda PID, RUN_ID y log para revisar el entrenamiento sin bloquear consola.
set -eo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_ft50_lr8e6}"
export RUN_ID
export FINE_TUNE_LAYERS="${FINE_TUNE_LAYERS:-50}"
export FINE_TUNE_EPOCHS="${FINE_TUNE_EPOCHS:-40}"
export FINE_TUNE_LR="${FINE_TUNE_LR:-8e-6}"
export AUTO_SYNC_WINDOWS="${AUTO_SYNC_WINDOWS:-1}"

mkdir -p ejecuciones_logs

LOG_FILE="${LOG_FILE:-$PWD/ejecuciones_logs/current_mobilenet_training.log}"
PID_FILE="$PWD/ejecuciones_logs/current_mobilenet_training.pid"
RUN_ID_FILE="$PWD/ejecuciones_logs/current_mobilenet_training_run_id.txt"

{
  echo "RUN_ID=$RUN_ID"
  echo "FINE_TUNE_LAYERS=$FINE_TUNE_LAYERS"
  echo "FINE_TUNE_EPOCHS=$FINE_TUNE_EPOCHS"
  echo "FINE_TUNE_LR=$FINE_TUNE_LR"
  echo "AUTO_SYNC_WINDOWS=$AUTO_SYNC_WINDOWS"
  echo
} > "$LOG_FILE"

nohup python3 -u tensorflow8_mobilenet.py >> "$LOG_FILE" 2>&1 < /dev/null &
PID="$!"

echo "$PID" > "$PID_FILE"
echo "$RUN_ID" > "$RUN_ID_FILE"

echo "pid=$PID"
echo "run_id=$RUN_ID"
echo "log=$LOG_FILE"
