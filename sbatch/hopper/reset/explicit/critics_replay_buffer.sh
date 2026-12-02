#!/bin/bash
#SBATCH --job-name="hopper/reset/explicit/critics_replay_buffer"
#SBATCH --partition=rocky
#SBATCH --constraint="type_d"
#SBATCH --gpus=0
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e

module purge
module load Python
conda activate nhd_env

export GIT_PYTHON_REFRESH=quiet
export RESET_MODE=critics_replay_buffer

CONFIG="config/hopper/reset/explicit.yaml"
CHECKPOINT="checkpoints/hopper/reset/explicit/critics_replay_buffer.pt"
RUN_PREFIX="reset/explicit/critics_replay_buffer"
LOG_PREFIX="logs/hopper/reset/explicit/critics_replay_buffer"
REPORT_DIR="reports/metrics/hopper/reset/explicit/critics_replay_buffer"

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
