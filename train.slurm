#!/bin/bash
#SBATCH --job-name=pianogen
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=pianogen-%j.log

set -e
cd "$SLURM_SUBMIT_DIR"
# Load your cluster's Python/CUDA modules before submitting.
source .venv/bin/activate

if [ -f runs/pianogen/last.pt ]; then
    srun python -u main.py train --device cuda --resume runs/pianogen/last.pt
else
    srun python -u main.py train --device cuda
fi
