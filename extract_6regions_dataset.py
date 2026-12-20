"""Extract storm events for all 6 regions from all downloaded SEVIR HDF5 files into a processed HDF5 dataset.
Regions:
  Source (Training): Kansas, Florida, Colorado
  Target (Testing):  Tennessee, North Carolina, Iowa
"""

from pathlib import Path
import h5py
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("data/raw/vil")
CANDIDATES_FILE = Path("data/raw/region_event_candidates.csv")
OUTPUT_FILE = Path("data/processed/vil_6regions.h5")

REGIONS = {
    "source": ["Kansas", "Florida", "Colorado"],
    "target": ["Tennessee", "North Carolina", "Iowa"],
}
ALL_REGIONS = REGIONS["source"] + REGIONS["target"]

def main():
    print("=" * 60)
    print("Extracting 6-Region Dataset from SEVIR Storm Events")
    print("=" * 60)

    if not CANDIDATES_FILE.exists():
        catalog_path = Path("data/raw/CATALOG.csv")
        if catalog_path.exists():
            print("CANDIDATES_FILE missing. Automatically generating from CATALOG.csv...")
            import subprocess, sys
            subprocess.run([sys.executable, "select_region_events.py"], check=True)
        else:
            raise FileNotFoundError(
                f"Missing candidates file: {CANDIDATES_FILE} and CATALOG.csv not found.\n"
                f"Please run 'python download_storm_files.py' first to download the catalog and raw files."
            )

    candidates = pd.read_csv(CANDIDATES_FILE, low_memory=False)
    candidates = candidates[candidates["region"].isin(ALL_REGIONS)].copy()

    # Map candidate file_names (e.g. 'vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5')
    # to local raw filenames in data/raw/vil/
    candidates["local_filename"] = candidates["file_name"].apply(lambda p: Path(p).name)

    # Check which raw files exist locally
    available_files = {f.name: f for f in RAW_DIR.glob("*.h5")}
    print(f"Found {len(available_files)} raw HDF5 files in {RAW_DIR}")

    matched_candidates = candidates[candidates["local_filename"].isin(available_files)].copy()
    print(f"Total matching candidate records across available files: {len(matched_candidates)}")
    print(matched_candidates.groupby("region")["id"].nunique().to_string())

    # Map each file to the event IDs to extract
    events_to_extract = []
    # Deduplicate: if an event is in multiple regions, record its first primary assignment
    seen_ids = set()
    for _, row in matched_candidates.iterrows():
        eid = str(row["id"]).strip()
        if eid not in seen_ids:
            seen_ids.add(eid)
            events_to_extract.append({
                "id": eid,
                "region": row["region"],
                "local_filename": row["local_filename"],
            })

    extract_df = pd.DataFrame(events_to_extract)
    print(f"\nUnique storm events to extract: {len(extract_df)}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # First pass: map events to their file index
    file_groups = extract_df.groupby("local_filename")

    total_events = len(extract_df)
    with h5py.File(OUTPUT_FILE, "w") as dst:
        id_ds = dst.create_dataset(
            "id",
            shape=(total_events,),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        vil_ds = dst.create_dataset(
            "vil",
            shape=(total_events, 384, 384, 49),
            dtype="uint8",
            chunks=(1, 384, 384, 49),
            compression="lzf",
        )

        global_idx = 0
        for local_name, group in file_groups:
            raw_path = available_files[local_name]
            print(f"\nReading {local_name} (extracting {len(group)} events)...")

            with h5py.File(raw_path, "r", rdcc_nbytes=1024*1024*512) as src:
                src_ids = [
                    x.decode("utf-8").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()
                    for x in src["id"][:]
                ]
                id_map = {eid: idx for idx, eid in enumerate(src_ids)}

                # Sort matching events by src_idx for 100x faster sequential disk streaming
                matching = []
                for _, row in group.iterrows():
                    eid = row["id"]
                    if eid in id_map:
                        matching.append((id_map[eid], eid))
                    else:
                        print(f"Warning: ID {eid} not found in {local_name}")

                matching.sort(key=lambda item: item[0])

                for src_idx, eid in tqdm(matching, desc=local_name):
                    id_ds[global_idx] = eid
                    vil_ds[global_idx] = src["vil"][src_idx]
                    global_idx += 1

        # If any events were missing, resize datasets
        if global_idx < total_events:
            print(f"Resizing dataset to {global_idx} extracted events...")
            id_ds.resize((global_idx,))
            vil_ds.resize((global_idx, 384, 384, 49))

    print(f"\nExtracted dataset saved to: {OUTPUT_FILE}")
    print(f"Final size: {OUTPUT_FILE.stat().st_size / (1024**2):.2f} MB")
    print("=" * 60)

if __name__ == "__main__":
    main()
