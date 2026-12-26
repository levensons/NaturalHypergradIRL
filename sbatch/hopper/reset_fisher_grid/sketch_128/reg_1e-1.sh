#!/bin/bash
#SBATCH --job-name="hopper/reset_fisher_grid/sketch_128/reg_1e-1"
#SBATCH --partition=rocky
#SBATCH --constraint="type_d"
#SBATCH --gpus=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-12:00:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e
cd "$SLURM_SUBMIT_DIR"

module purge
module load Python
conda activate nhd_env

export GIT_PYTHON_REFRESH=quiet

export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

NAME="reg_1e-1"
GRID="reset_fisher_grid/sketch_128"

MLFLOW_RUN_DIR="$SLURM_SUBMIT_DIR/mlflow/hopper/${GRID}/${NAME}/$SLURM_JOB_ID"
mkdir -p "$MLFLOW_RUN_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$MLFLOW_RUN_DIR/mlflow.db"

CONFIG="config/hopper/${GRID}/${NAME}.yaml"
OUTPUT="hopper/${GRID}/${NAME}/${SLURM_JOB_ID}"
CHECKPOINT="checkpoints/${OUTPUT}/irl.pt"
RUN_PREFIX="${GRID}/${NAME}"
LOG_PREFIX="logs/${OUTPUT}"

# IRL outer training
timeout --signal=SIGINT 24h python -m src.irl.train \
    --env hopper \
    --method fisher \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/irl_training" \
    --log-dir "$LOG_PREFIX/irl_training" \
    || [ $? -eq 124 ]

# Final policy training
test -s "$CHECKPOINT"
timeout --signal=SIGINT 12h python -m src.irl.policy_final_training \
    --env hopper \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/final_policy_training" \
    --log-dir "$LOG_PREFIX/final_policy_training"

# Evaluate the final policy
python -m src.evaluation.evaluate \
    --env hopper \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --report-dir "reports/metrics/${OUTPUT}"
