#!/bin/bash
#SBATCH --job-name="hopper/lr_grid/1e-5"
#SBATCH --partition=rocky
#SBATCH --constraint="type_d"
#SBATCH --gpus=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-15:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e

module purge
module load Python
conda activate nhd_env

NAME="1e-5"
GRID="lr_grid"

MLFLOW_RUN_DIR="$SLURM_SUBMIT_DIR/mlflow/${GRID}/$SLURM_JOB_ID"
mkdir -p "$MLFLOW_RUN_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$MLFLOW_RUN_DIR/mlflow.db"

export GIT_PYTHON_REFRESH=quiet

CONFIG="config/hopper/${GRID}/${NAME}.yaml"
CHECKPOINT="checkpoints/hopper/${GRID}/${NAME}.pt"
RUN_PREFIX="${GRID}/${NAME}"
LOG_PREFIX="logs/hopper/${GRID}/${NAME}"
REPORT_DIR="reports/metrics/hopper/${GRID}/${NAME}"

# 1. IRL outer training
timeout --signal=SIGINT 12h python -m src.irl.train \
    --env hopper \
    --method fisher \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/irl_training" \
    --log-dir "$LOG_PREFIX/irl_training" \
    || [ $? -eq 124 ]
