# Probabilistic Spatiotemporal Nowcasting Under Geographic Domain Shift

A multi-region, pattern-aware study of precipitation nowcasting on SEVIR VIL radar data.
Models are trained on storms from three **source** regions (Kansas, Florida, Colorado) and
tested on three **unseen target** regions (Tennessee, North Carolina, Iowa). Given 60 minutes
of radar (12 frames at 5-minute spacing), each model predicts the next 60 minutes (12 frames).

## Models and training regimes

Two backbones, each trained under three regimes:

| Regime | Description | ConvLSTM | Earthformer-style |
|---|---|---|---|
| E1 | Forecast loss only (masked MAE/MSE) | ConvLSTM | EF-S |
| E2 | + convective-pattern head (BCE + Dice on cores ≥ 35 dBZ, VIL ≥ 74) | ConvLSTM-P | EF-S-P |
| E3 | + Gaussian latent (spatial KL, beta warm-up) for probabilistic ensembles | ConvLSTM-PL | EF-S-PL |

Baselines: persistence, and the released Earthformer (Gao et al., NeurIPS 2022) checkpoint.

Evaluation covers MAE/RMSE, CSI/POD/FAR at VIL thresholds 16, 74, 133 and 160, CRPS and
ensemble spread for E3, and object-based storm metrics, all reported per lead time and per region.

## Repository layout

```
src/                  ConvLSTM pipeline
  data/               HDF5 dataset, geographic split, transforms
  models/             ConvLSTM cell, encoder/decoder forecaster, latent head, persistence
  losses/             masked forecast losses, spatial KL, pattern BCE+Dice, combined loss
  metrics/            pixel metrics (MAE, RMSE, CSI, POD, FAR) and object metrics
  train.py            training entry point
  evaluate.py         evaluation and cross-model comparison
configs/              experiment configs (data, E1, E2, E3)
earthformer/          cuboid-attention Earthformer-style model (E1–E3), train/test scripts
comparison/           scoring of all models + official Earthformer on unseen storms
  earthformer_official/   official Earthformer code (Apache-2.0, see LICENSE)
  results/            comparison tables and figures
paper/                paper source, figures, tables and analysis scripts
manifests/            train / validation / test event splits (CSV)
outputs/metrics/      evaluation metrics (CSV)
outputs/logs/*/       per-epoch training curves (train_log.csv)
slides/make_figures.py, slides/geo/   data/model loaders and map data used by paper scripts
tests/                unit tests (pytest)
*.py (root)           data download, selection and preprocessing scripts
*.sh (root)           Slurm job scripts (Alliance Canada, H100)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

SEVIR VIL storm-event files are downloaded anonymously from the public SEVIR S3 bucket.
The raw and processed data (~35 GB) are not included in this repository.

First place the SEVIR catalog at `data/raw/CATALOG.csv`
(`aws s3 cp --no-sign-request s3://sevir/CATALOG.csv data/raw/`), then:

```bash
python select_region_events.py       # candidate events per region -> data/raw/region_event_candidates.csv
python download_storm_files.py       # VIL storm-event HDF5 files (2017–2019)
python extract_6regions_dataset.py   # -> data/processed/vil_6regions.h5
python create_fast_dataset.py        # 256x256 chunked dataset -> data/processed/vil_fast_256.h5
```

On the cluster, `prepare_multiregion_data.sh` runs the last two steps.
The splits used in the paper are already in `manifests/`.

## Training

ConvLSTM (E1, E2, E3):

```bash
python -m src.train --config configs/baseline_e1.yaml
python -m src.train --config configs/pattern_aware_e2.yaml
python -m src.train --config configs/probabilistic_e3.yaml
```

Earthformer-style model:

```bash
python earthformer/train.py --regime all     # or e1 / e2 / e3
```

Slurm versions: `train_convlstm_h100.sh` and `earthformer/train_h100.sh`
(set `--account` to your own allocation first).

Checkpoints are written to `outputs/checkpoints/` (not included in the repository).

## Evaluation

```bash
# one model on one split (source_val, target_test, target_test_iowa, ...)
python -m src.evaluate --config configs/probabilistic_e3.yaml --split target_test

# cross-model, cross-region comparison tables and figures
python -m src.evaluate --compare

# Earthformer-style models
python earthformer/test.py --regime all
```

Comparison with the official Earthformer on storms neither model has seen:

```bash
python -m comparison.compare          # -> comparison/results/per_window.csv
python comparison/summarize.py        # tables and figures
```

## Paper

```bash
python paper/reevaluate.py            # re-score all checkpoints -> paper/results/per_window.csv
python paper/analyze.py               # tables -> paper/tables/
python paper/figures.py               # figures -> paper/figures/
cd paper && latexmk -pdf main.tex
```

The compiled paper is `paper/main.pdf`.

## Tests

```bash
pytest tests/
```
