#!/bin/bash
#SBATCH --account=bdta-dtai-gh
#SBATCH --partition=ghx4
### NODE/CPU/MEM/GPU  ### # can add mem gpu bind params below optionally
#SBATCH --mem=118G
#SBATCH --cpus-per-gpu=72

### ADDITIONAL RUN INFO ###
#SBATCH --array=0
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2

### LOG INFO ###
#SBATCH --job-name=baseline-2.7b|10m
#SBATCH --output=logs/slurm/slowrun/baseline-2.7b|10m-%A-%a.log

set -euo pipefail

RUN_NAME="baseline-2.7b|10m"
DATA_DIR="/work/hdd/beex/ndaithankar/datasets/fineweb_10m_chunked/"

torchrun --standalone --nproc_per_node=2 train.py -- \
    --run "${RUN_NAME}" \
    --input_bin "${DATA_DIR}/fineweb_train.pt" \
    --input_val_bin "${DATA_DIR}/fineweb_val.pt"
