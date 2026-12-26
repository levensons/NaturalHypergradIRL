#!/bin/bash
#SBATCH --job-name="hopper/frequent_fisher/baseline_reg_steps_trajs/n_agent_trajs_100/n_inner_steps_10000/fisher_reg_1e4"
#SBATCH --partition=rocky
#SBATCH --constraint="type_d"
#SBATCH --gpus=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:05:00

set -e
cd "$SLURM_SUBMIT_DIR"

module purge
module load Python
conda activate nhd_env

export GIT_PYTHON_REFRESH=quiet

export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

NAME="1e4"
GRID="frequent_fisher/baseline_reg_steps_trajs/n_agent_trajs_100/n_inner_steps_10000"

MLFLOW_RUN_DIR="$SLURM_SUBMIT_DIR/mlflow/hopper/${GRID}/$SLURM_JOB_ID"
mkdir -p "$MLFLOW_RUN_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$MLFLOW_RUN_DIR/mlflow.db"

CONFIG="config/hopper/${GRID}/${NAME}.yaml"
OUTPUT="hopper/${GRID}/${NAME}/${SLURM_JOB_ID}"
CHECKPOINT="checkpoints/${OUTPUT}/irl.pt"
RUN_PREFIX="${GRID}/${NAME}"
LOG_PREFIX="logs/${OUTPUT}"

# IRL outer training only
timeout --signal=SIGINT 12h python -m src.irl.train \
    --env hopper \
    --method fisher \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/irl_training" \
    --log-dir "$LOG_PREFIX/irl_training" \
    || [ $? -eq 124 ]
