#!/bin/bash
#SBATCH --job-name="hopper/reset/sketch/beta_1e-2_steps_100000"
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
export RESET_MODE=default

NAME="beta_1e-2_steps_100000"

CONFIG="config/hopper/beta_inner_steps_grid/${NAME}.yaml"
CHECKPOINT="checkpoints/hopper/beta_inner_steps_grid/${NAME}.pt"
RUN_PREFIX="beta_inner_steps_grid/${NAME}"
LOG_PREFIX="logs/hopper/beta_inner_steps_grid/${NAME}"
REPORT_DIR="reports/metrics/hopper/beta_inner_steps_grid/${NAME}"

# 1. IRL outer training: 24 hours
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