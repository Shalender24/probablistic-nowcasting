#!/bin/bash
# ==============================================================================
# Alliance Canada Slurm Submission Script
# Architecture: ConvLSTM Forecaster (E1 Baseline, E2 Pattern-Aware, E3 Probabilistic)
# Hardware: NVIDIA H100 / GPU Allocation
# ==============================================================================

#SBATCH --job-name=convlstm_multiregion
#SBATCH --account=def-sramanna      # <-- Replace with your Alliance Canada account
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=outputs/logs/slurm-convlstm-%j.out
#SBATCH --error=outputs/logs/slurm-convlstm-%j.err

echo "Job started on $(hostname) at $(date)"

# 1. Load Modules & Activate Environment
module load python/3.10
module load cuda/12.2
source .venv/bin/activate

# 2. Stage Dataset on Local NVMe SSD if available, or use data/processed/vil_fast_256.h5
if [ -n "$SLURM_TMPDIR" ] && [ -f "data/processed/vil_fast_256.h5" ]; then
    echo "Staging dataset to local NVMe SSD: $SLURM_TMPDIR"
    cp data/processed/vil_fast_256.h5 $SLURM_TMPDIR/
fi

# 3. Train ConvLSTM Regimes (E1, E2, E3)
echo "=== Training ConvLSTM E1 Baseline ==="
python -m src.train --config configs/baseline_e1.yaml

echo "=== Training ConvLSTM E2 Pattern-Aware ==="
python -m src.train --config configs/pattern_aware_e2.yaml

echo "=== Training ConvLSTM E3 Probabilistic ==="
python -m src.train --config configs/probabilistic_e3.yaml

# 4. Evaluate ConvLSTM on Target Test Datasets
echo "=== Evaluating E1 Baseline on Target Test ==="
python -m src.evaluate --config configs/baseline_e1.yaml --split target_test

echo "=== Evaluating E2 Pattern-Aware on Target Test ==="
python -m src.evaluate --config configs/pattern_aware_e2.yaml --split target_test

echo "=== Evaluating E3 Probabilistic on Target Test ==="
python -m src.evaluate --config configs/probabilistic_e3.yaml --split target_test

echo "Job completed successfully at $(date)"
