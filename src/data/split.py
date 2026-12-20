"""Geographic split generator for SEVIR VIL dataset.

Reads HDF5 events and region candidate mappings, partitions source events
into deterministic train/val splits, assigns target events to test,
and produces frozen manifest CSV files.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_split_manifests(
    h5_path: str | Path,
    candidates_csv: str | Path,
    source_region: str | list[str],
    target_region: str | list[str],
    train_events: int,
    val_events: int,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate and save deterministic split manifest CSV files.

    Args:
        h5_path: Path to HDF5 file containing 'id' and 'vil' datasets.
        candidates_csv: Path to region_event_candidates.csv mapping event IDs to regions.
        source_region: Name or list of source regions (e.g. ['Kansas', 'Nebraska', 'Iowa']).
        target_region: Name or list of target regions (e.g. ['Tennessee', 'North Carolina', 'Virginia']).
        train_events: Number of source events for training (or None/negative for all remaining after val).
        val_events: Number of source events for validation.
        output_dir: Directory where manifests will be saved.
        seed: Random seed for shuffling source events.

    Returns:
        Dictionary with keys 'source_train', 'source_val', 'target_test',
        each mapping to a DataFrame with columns [event_id, h5_index, region].
    """
    h5_path = Path(h5_path)
    candidates_csv = Path(candidates_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_regions = [source_region] if isinstance(source_region, str) else list(source_region)
    target_regions = [target_region] if isinstance(target_region, str) else list(target_region)

    if not h5_path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    if not candidates_csv.is_file():
        raise FileNotFoundError(f"Candidates CSV not found: {candidates_csv}")

    # 1. Load HDF5 event IDs preserving original index
    logger.info("Loading HDF5 event IDs from %s", h5_path)
    with h5py.File(h5_path, "r") as f:
        if "id" not in f:
            raise KeyError(f"Expected 'id' dataset in {h5_path}")
        raw_ids = f["id"][:]
        total_vil_samples = f["vil"].shape[0] if "vil" in f else len(raw_ids)

    h5_event_ids: list[str] = [
        eid.decode("utf-8").strip() if isinstance(eid, (bytes, np.bytes_)) else str(eid).strip()
        for eid in raw_ids
    ]
    logger.info("Found %d events in HDF5 file.", len(h5_event_ids))

    # 2. Load the region candidates CSV
    logger.info("Loading region candidates from %s", candidates_csv)
    candidates_df = pd.read_csv(candidates_csv, usecols=["id", "region"])
    candidates_df["id"] = candidates_df["id"].astype(str).str.strip()
    candidates_df["region"] = candidates_df["region"].astype(str).str.strip()
    candidates_df = candidates_df.drop_duplicates(subset=["id", "region"])

    # 3. Assign each HDF5 event to a primary region
    source_df = candidates_df[candidates_df["region"].isin(source_regions)]
    target_df = candidates_df[candidates_df["region"].isin(target_regions)]

    source_candidates = set(source_df["id"])
    target_candidates = set(target_df["id"])

    source_region_map = dict(zip(source_df["id"], source_df["region"]))
    target_region_map = dict(zip(target_df["id"], target_df["region"]))

    source_records: list[dict[str, Any]] = []
    target_records: list[dict[str, Any]] = []
    unassigned_records: list[dict[str, Any]] = []

    for idx, event_id in enumerate(h5_event_ids):
        in_source = event_id in source_candidates
        in_target = event_id in target_candidates

        if in_source:
            source_records.append({
                "event_id": event_id,
                "h5_index": idx,
                "region": source_region_map.get(event_id, source_regions[0]),
            })
        elif in_target:
            target_records.append({
                "event_id": event_id,
                "h5_index": idx,
                "region": target_region_map.get(event_id, target_regions[0]),
            })
        else:
            logger.warning("Event %s (h5_index=%d) has no match for %s or %s. Excluded.",
                           event_id, idx, source_regions, target_regions)
            unassigned_records.append({"event_id": event_id, "h5_index": idx})

    logger.info("Found %d source events and %d target events (unassigned: %d).",
                len(source_records), len(target_records), len(unassigned_records))

    # 4. Partition Source events into train and val
    if train_events is None or train_events < 0:
        actual_train_events = len(source_records) - val_events
    else:
        actual_train_events = train_events

    if len(source_records) < actual_train_events + val_events:
        raise ValueError(
            f"Not enough source events ({len(source_records)}) to satisfy "
            f"train ({actual_train_events}) + val ({val_events}) requirement."
        )

    # Sort source events alphabetically for deterministic starting point
    source_records.sort(key=lambda r: r["event_id"])

    # Shuffle with fixed seed for deterministic reproducibility
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(source_records))
    shuffled_source = [source_records[i] for i in perm]

    train_records = shuffled_source[:actual_train_events]
    val_records = shuffled_source[actual_train_events : actual_train_events + val_events]

    # 5. Assign all Target events to target_test
    # Sort target events by event_id for consistent ordering
    target_records.sort(key=lambda r: r["event_id"])
    test_records = target_records

    # Build DataFrames
    columns = ["event_id", "h5_index", "region"]
    train_df = pd.DataFrame(train_records, columns=columns)
    val_df = pd.DataFrame(val_records, columns=columns)
    test_df = pd.DataFrame(test_records, columns=columns)

    # 6. Verify integrity assertions
    assigned_total = len(train_df) + len(val_df) + len(test_df)
    verify_split_integrity(train_df, val_df, test_df, assigned_total)

    # Check that h5_index values are valid
    for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for h5_idx in df["h5_index"]:
            if h5_idx < 0 or h5_idx >= total_vil_samples:
                raise IndexError(
                    f"Invalid h5_index {h5_idx} in {split_name} manifest; "
                    f"HDF5 total samples: {total_vil_samples}"
                )

    # 7. Save manifests as CSV files
    train_path = output_dir / "source_train.csv"
    val_path = output_dir / "source_val.csv"
    test_path = output_dir / "target_test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info("Saved %s (%d rows)", train_path, len(train_df))
    logger.info("Saved %s (%d rows)", val_path, len(val_df))
    logger.info("Saved %s (%d rows)", test_path, len(test_df))

    # Also save separate per-region target manifests for regional breakdown evaluation
    for r in target_regions:
        r_df = test_df[test_df["region"] == r]
        clean_r_name = r.lower().replace(" ", "_")
        r_path = output_dir / f"target_test_{clean_r_name}.csv"
        r_df.to_csv(r_path, index=False)
        logger.info("Saved %s (%d rows)", r_path, len(r_df))

    return {
        "source_train": train_df,
        "source_val": val_df,
        "target_test": test_df,
    }


def load_split_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load a previously saved manifest CSV.

    Args:
        manifest_path: Path to manifest CSV file.

    Returns:
        DataFrame with columns [event_id, h5_index, region].
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    required_cols = {"event_id", "h5_index", "region"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Manifest {manifest_path} missing required columns. Expected {required_cols}, found {list(df.columns)}"
        )
    df["event_id"] = df["event_id"].astype(str)
    df["h5_index"] = df["h5_index"].astype(int)
    df["region"] = df["region"].astype(str)
    return df


def verify_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    total_events: int,
) -> None:
    """Assert no overlap between splits and correct total count.

    Raises:
        AssertionError: If any integrity constraint is violated.
    """
    train_ids = set(train_df["event_id"])
    val_ids = set(val_df["event_id"])
    test_ids = set(test_df["event_id"])

    # Check duplicate events within any individual split
    if len(train_ids) != len(train_df):
        raise AssertionError("source_train manifest contains duplicate event IDs.")
    if len(val_ids) != len(val_df):
        raise AssertionError("source_val manifest contains duplicate event IDs.")
    if len(test_ids) != len(test_df):
        raise AssertionError("target_test manifest contains duplicate event IDs.")

    # Check pairwise disjointness
    train_val_overlap = train_ids.intersection(val_ids)
    if train_val_overlap:
        raise AssertionError(f"Overlap detected between train and val: {train_val_overlap}")

    train_test_overlap = train_ids.intersection(test_ids)
    if train_test_overlap:
        raise AssertionError(f"Overlap detected between train and test: {train_test_overlap}")

    val_test_overlap = val_ids.intersection(test_ids)
    if val_test_overlap:
        raise AssertionError(f"Overlap detected between val and test: {val_test_overlap}")

    # Check total count
    # Issue 12 fix: the original check compared len(all_assigned) against total_events
    # which was itself computed as len(train)+len(val)+len(test), making it a tautology
    # that could never catch duplicate event IDs across splits. The correct check is:
    # the number of UNIQUE events must equal the SUM of the three split sizes.
    # If an event appears in two splits, the union shrinks but the sum stays the same.
    all_assigned = train_ids | val_ids | test_ids
    if len(all_assigned) != len(train_df) + len(val_df) + len(test_df):
        raise AssertionError(
            f"Duplicate event IDs exist across splits: "
            f"{len(all_assigned)} unique vs {len(train_df) + len(val_df) + len(test_df)} total rows."
        )


def main() -> None:
    """CLI entry point for generating split manifests using configs/data.yaml."""
    parser = argparse.ArgumentParser(description="Generate geographic split manifests.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data config YAML.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    source_reg = cfg.get("source_regions", cfg.get("source_region"))
    target_reg = cfg.get("target_regions", cfg.get("target_region"))

    manifests = generate_split_manifests(
        h5_path=cfg["h5_path"],
        candidates_csv=cfg["candidates_csv"],
        source_region=source_reg,
        target_region=target_reg,
        train_events=cfg.get("train_events", -1),
        val_events=cfg.get("val_events", 20),
        output_dir=cfg.get("split_manifest_dir", "manifests"),
        seed=42,
    )

    print("\nSuccessfully generated manifests:")
    for split_name, df in manifests.items():
        print(f"  {split_name:12s}: {len(df):2d} events -> {list(df['event_id'])}")


if __name__ == "__main__":
    main()
