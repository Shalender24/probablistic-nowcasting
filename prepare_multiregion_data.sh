#!/bin/bash
# ==============================================================================
# Alliance Canada Data Preparation Script: Multi-Region Dataset
# Extracts 6 regions (Kansas, Florida, Colorado -> Tennessee, North Carolina, Iowa)
# and builds optimized fast-chunked HDF5 dataset + manifests.
# ==============================================================================

#SBATCH --job-name=prep_multiregion
#SBATCH --account=def-sramanna      # <-- Replace with your Alliance Canada account
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/slurm-dataprep-%j.out
#SBATCH --error=outputs/logs/slurm-dataprep-%j.err

echo "Data prep started on $(hostname) at $(date)"

# 1. Load Modules & Activate Environment
module load python/3.10
source .venv/bin/activate

# 2. Extract multi-region storm events from raw HDF5 files
echo "Step 1: Extracting multi-region events into data/processed/vil_6regions.h5..."
python extract_6regions_dataset.py

# 3. Optimize & pre-resize to 256x256 fast LZF chunks
echo "Step 2: Building ultra-fast training dataset data/processed/vil_fast_256.h5..."
python create_fast_dataset.py

# 4. Generate frozen train/val/test split manifests
echo "Step 3: Generating multi-region split manifests..."
python -m src.data.split --config configs/data.yaml

echo "Data preparation completed successfully at $(date)"
