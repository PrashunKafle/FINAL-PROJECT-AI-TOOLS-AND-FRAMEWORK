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

RUN_DIR="runs/training"
if [ -f "$RUN_DIR/last.pt" ]; then
    srun python -u main.py train --device cuda --run-dir "$RUN_DIR" --resume "$RUN_DIR/last.pt"
else
    srun python -u main.py train --device cuda --run-dir "$RUN_DIR"
fi
