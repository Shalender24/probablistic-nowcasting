#!/bin/bash
# ==============================================================================
# Alliance Canada Slurm Submission Script
# Architecture: Probabilistic Space-Time Earthformer with Latent CVAE
# Hardware: NVIDIA H100 1g.10gb MIG Allocation
# ==============================================================================

#SBATCH --job-name=earthformer_cvae
#SBATCH --account=def-sramanna      # <-- Replace with your Alliance Canada account
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:30:00                # Full training finishes in ~45-60 min
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --output=outputs/logs/slurm-%j.out
#SBATCH --error=outputs/logs/slurm-%j.err


echo "Job started on $(hostname) at $(date)"

# 1. Load Modules & Activate Environment
module load python/3.10
module load cuda/12.2
source .venv/bin/activate

# 2. Stage Dataset on Local NVMe SSD ($SLURM_TMPDIR)
echo "Staging dataset to high-speed local SSD: $SLURM_TMPDIR"
cp data/processed/vil_fast_256.h5 $SLURM_TMPDIR/

# 3. Execute End-to-End Training across E1, E2, and E3 Regimes
# (Use --regime e3 for just probabilistic, or --regime all to train E1, E2, E3)
echo "Starting Earthformer End-to-End Training in BF16 Mixed Precision..."
python -m earthformer.train \
    --config earthformer/config.yaml \
    --regime all \
    --h5_path $SLURM_TMPDIR/vil_fast_256.h5 \
    --batch_size 4 \
    --epochs 50 \
    --precision bf16

# 4. Execute Benchmark Comparison Evaluation across E0, E1, E2, E3 (Multi-Region Targets)
echo "Starting Multi-Region Target Domain Evaluation (E0, E1, E2, E3)..."
python -m earthformer.test \
    --config earthformer/config.yaml \
    --regime all \
    --h5_path $SLURM_TMPDIR/vil_fast_256.h5 \
    --num_samples 10

echo "Job completed successfully at $(date)"
