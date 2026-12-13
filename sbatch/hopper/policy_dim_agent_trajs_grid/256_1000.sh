#!/bin/bash
#SBATCH --job-name="hopper/policy_dim_agent_trajs_grid/256_1000"
#SBATCH --partition=rocky
#SBATCH --constraint="type_d"
#SBATCH --gpus=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-12:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e

module purge
module load Python
conda activate nhd_env

export GIT_PYTHON_REFRESH=quiet

NAME="256_1000"
GRID="policy_dim_agent_trajs_grid"

MLFLOW_RUN_DIR="$SLURM_SUBMIT_DIR/mlflow/hopper/${GRID}/$SLURM_JOB_ID"
mkdir -p "$MLFLOW_RUN_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$MLFLOW_RUN_DIR/mlflow.db"

CONFIG="config/hopper/${GRID}/${NAME}.yaml"
CHECKPOINT="checkpoints/hopper/${GRID}/${NAME}.pt"
RUN_PREFIX="${GRID}/${NAME}"
LOG_PREFIX="logs/hopper/${GRID}/${NAME}"
REPORT_DIR="reports/metrics/hopper/${GRID}/${NAME}"

# 1. IRL outer training
timeout --signal=SIGINT 24h python -m src.irl.train \
    --env hopper \
    --method fisher \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/irl_training" \
    --log-dir "$LOG_PREFIX/irl_training" \
    || [ $? -eq 124 ]

# 2. Final policy training on the learned reward
python -m src.irl.policy_final_training \
    --env hopper \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/final_policy_training" \
    --log-dir "$LOG_PREFIX/final_policy_training"

# 3. Final evaluation
python -m src.evaluation.evaluate \
    --env hopper \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --report-dir "$REPORT_DIR"