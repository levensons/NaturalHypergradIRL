#!/bin/bash
#SBATCH --job-name=hopper/svd_vs_qr/init
#SBATCH --partition=rocky
#SBATCH --constraint=type_d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=0
#SBATCH --time=0-03:00
#SBATCH --mail-user=nvsevriukov@edu.hse.ru
#SBATCH --mail-type=END,FAIL

set -e

module purge
module load Python
conda activate nhd_env

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export GIT_PYTHON_REFRESH=quiet
export SAC_RESET_MODE=critics

export D_PATH="checkpoints/hopper/svd_vs_qr/D.pt"
export G_PATH="checkpoints/hopper/svd_vs_qr/g.pt"

CONFIG="config/hopper/svd_vs_qr/init.yaml"
CHECKPOINT="checkpoints/hopper/svd_vs_qr/init.pt"
RUN_PREFIX="svd_vs_qr/init"
LOG_PREFIX="logs/hopper/svd_vs_qr/init"

python -m src.irl.train \
    --env hopper \
    --method fisher \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --run-name "$RUN_PREFIX/irl_training" \
    --log-dir "$LOG_PREFIX/irl_training"
