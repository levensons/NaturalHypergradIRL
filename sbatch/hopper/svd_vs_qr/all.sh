#!/bin/bash
#SBATCH --job-name=hopper/svd_vs_qr/all
#SBATCH --partition=rocky
#SBATCH --constraint=type_d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=0
#SBATCH --time=4-00:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e

module purge
module load Python
conda activate nhd_env

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export GIT_PYTHON_REFRESH=quiet

CHECKPOINT_DIR="checkpoints/hopper/svd_vs_qr"
CONFIG_DIR="config/hopper/svd_vs_qr"
CHECKPOINT="${CHECKPOINT_DIR}/init.pt"
D_PATH="${CHECKPOINT_DIR}/D.pt"
G_PATH="${CHECKPOINT_DIR}/g.pt"

# Check input files
for FILE in "$CHECKPOINT" "$D_PATH" "$G_PATH"; do
    if [ ! -f "$FILE" ]; then
        echo "ERROR: File not found: $FILE"
        exit 1
    fi
done

run_benchmark() {
    NAME="$1"

    CONFIG="${CONFIG_DIR}/${NAME}.yaml"
    LOG_DIR="logs/hopper/svd_vs_qr/${NAME}"
    SOLUTION="${CHECKPOINT_DIR}/solutions/${NAME}.pt"

    if [ ! -f "$CONFIG" ]; then
        echo "ERROR: Config not found: $CONFIG"
        exit 1
    fi

    mkdir -p "$LOG_DIR" "$(dirname "$SOLUTION")"

    echo "=================================="
    echo "Starting benchmark: $NAME"
    echo "Config: $CONFIG"
    echo "=================================="

    python -u -m src.irl.benchmark_fisher_solve \
        --env hopper \
        --config "$CONFIG" \
        --checkpoint "$CHECKPOINT" \
        --D "$D_PATH" \
        --g "$G_PATH" \
        --run-name "svd_vs_qr/${NAME}" \
        --log-dir "$LOG_DIR" \
        --solution "$SOLUTION"

    echo "Completed benchmark: $NAME"
    echo "=================================="
}

# SVD and QR-SVD
for SIZE in 1 2 4 8 16 32 64 128 256 512; do
    for VARIANT in svd qr; do
        run_benchmark "${SIZE}_${VARIANT}"
    done
done

# Explicit and CG
for METHOD in explicit cg; do
    run_benchmark "$METHOD"
done

echo "=================================="
echo "All 22 benchmarks completed successfully"
echo "=================================="
