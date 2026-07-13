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
#SBATCH --job-name=mdlm-2.7b|10m
#SBATCH --output=logs/slurm/slowrun/mdlm-2.7b|10m-%A-%a.log

set -euo pipefail

# Toggle adaLN time conditioning here: "" for time-independent MDLM, or
# "--time-conditioning" for the DiT-style conditioned variant.
TIME_COND=""
VARIANT=$([ -n "$TIME_COND" ] && echo "timecond" || echo "notimecond")

RUN_NAME="mdlm-2.7b|10m|${VARIANT}"
DATA_DIR="/work/hdd/beex/ndaithankar/datasets/fineweb_10m_chunked/"

torchrun --standalone --nproc_per_node=2 train_mdlm.py -- \
    --run "${RUN_NAME}" \
    --input_bin "${DATA_DIR}/fineweb_train.pt" \
    --input_val_bin "${DATA_DIR}/fineweb_val.pt" \
    ${TIME_COND}
