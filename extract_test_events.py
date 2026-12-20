
import h5py
import pandas as pd
from pathlib import Path

SOURCE_FILE = Path(
    "data/raw/vil/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5"
)
CANDIDATES_FILE = Path("data/raw/region_event_candidates.csv")
OUTPUT_FILE = Path("data/processed/vil_test_sample.h5")

TARGET_FILE_NAME = (
    "vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5"
)
REGIONS = ["Kansas", "Tennessee"]
MAX_PER_REGION = 10

candidates = pd.read_csv(CANDIDATES_FILE, low_memory=False)
candidates = candidates[
    (candidates["file_name"] == TARGET_FILE_NAME)
    & (candidates["region"].isin(REGIONS))
].copy()

# Keep IDs separate by region; an event can appear in both.
selected = (
    candidates.sort_values("id")
    .groupby("region", group_keys=False)
    .head(MAX_PER_REGION)
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with h5py.File(SOURCE_FILE, "r") as src:
    source_ids = [
        x.decode("utf-8").strip()
        for x in src["id"][:]
    ]
    id_to_index = {event_id: i for i, event_id in enumerate(source_ids)}

    chosen_ids = selected["id"].astype(str).str.strip().tolist()
    chosen_ids = list(dict.fromkeys(chosen_ids))
    indices = sorted(id_to_index[event_id] for event_id in chosen_ids
                     if event_id in id_to_index)

    with h5py.File(OUTPUT_FILE, "w") as dst:
        dst.create_dataset(
            "id",
            data=[source_ids[i].encode("utf-8") for i in indices],
        )

        # Copy only the selected event sequences.
        data = dst.create_dataset(
            "vil",
            shape=(len(indices), 384, 384, 49),
            dtype=src["vil"].dtype,
            compression="gzip",
            compression_opts=4,
        )

        for out_i, src_i in enumerate(indices):
            data[out_i] = src["vil"][src_i]

print("Selected unique events:", len(indices))
print("Output:", OUTPUT_FILE)

print("\nSelected candidates by region:")
print(selected.groupby("region")["id"].nunique().to_string())
