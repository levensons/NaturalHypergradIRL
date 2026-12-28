#!/bin/bash
#SBATCH --job-name="hopper/sketch_size_grid/identity"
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

NAME="identity"
GRID="sketch_size_grid"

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

# Final training overwrites its input. Preserve the three IRL snapshots.
failed=0
for tag in best_outer_loss best_policy_nll last; do
    source_path="checkpoints/${OUTPUT}/${tag}.pt"
    final_path="checkpoints/${OUTPUT}/final_${tag}.pt"
    if [[ ! -s "$source_path" ]]; then
        echo "Missing IRL checkpoint: $source_path" >&2
        failed=1
        continue
    fi
    cp "$source_path" "$final_path"

    if ! timeout --signal=SIGINT 235m python -m src.irl.policy_final_training \
        --env hopper \
        --config "$CONFIG" \
        --checkpoint "$final_path" \
        --run-name "$RUN_PREFIX/final_policy_training/$tag" \
        --log-dir "$LOG_PREFIX/final_policy_training/$tag"; then
        echo "Final training failed: $tag" >&2
        failed=1
        continue
    fi

    python -m src.evaluation.evaluate \
        --env hopper \
        --config "$CONFIG" \
        --checkpoint "$final_path" \
        --report-dir "reports/metrics/${OUTPUT}/${tag}" || failed=1
done
exit "$failed"
