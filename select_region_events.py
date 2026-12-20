
import pandas as pd
from pathlib import Path

CATALOG = Path("data/raw/CATALOG.csv")
OUTPUT = Path("data/raw/region_event_candidates.csv")

df = pd.read_csv(CATALOG, low_memory=False)
vil = df[df["img_type"].str.upper() == "VIL"].copy()

# Start with storm events, which have populated event IDs.
storms = vil[
    vil["file_name"].str.contains("STORMEVENTS", case=False, na=False)
    & vil["event_id"].notna()
].copy()

# Approximate bounding boxes for the 3 Source and 3 Target states.
# Format: min_lat, max_lat, min_lon, max_lon
regions = {
    # 3 Source (Training) Regions: Contrasting Climates
    "Kansas":             (36.9, 40.1, -102.1, -94.5),  # Plains severe supercells
    "Florida":            (24.5, 31.0,  -87.6, -80.0),  # Maritime / sea-breeze pulse convection
    "Colorado":           (37.0, 41.0, -109.0, -102.0), # Mountain / orographic convection

    # 3 Target (Zero-Shot Testing) Regions: Distinct Unseen Climates
    "Tennessee":          (34.9, 36.7,  -90.4, -81.6),  # Appalachian foothills / interior plateau
    "North Carolina":     (33.8, 36.6,  -84.4, -75.4),  # Atlantic Piedmont / coastal plain
    "Iowa":               (40.3, 43.6,  -96.7, -90.1),  # Upper Midwest synoptic fronts
}

def intersects(row, bounds):
    min_lat, max_lat, min_lon, max_lon = bounds
    return (
        row["urcrnrlat"] >= min_lat
        and row["llcrnrlat"] <= max_lat
        and row["urcrnrlon"] >= min_lon
        and row["llcrnrlon"] <= max_lon
    )

results = []

for state, bounds in regions.items():
    selected = storms[storms.apply(intersects, axis=1, bounds=bounds)].copy()
    selected["region"] = state
    results.append(selected)

candidates = pd.concat(results, ignore_index=True)
candidates = candidates.drop_duplicates(["id", "region"])

columns = [
    "id", "event_id", "episode_id", "event_type",
    "time_utc", "file_name", "region",
    "llcrnrlat", "llcrnrlon", "urcrnrlat", "urcrnrlon",
]

candidates[columns].to_csv(OUTPUT, index=False)

print("Candidate records by region:")
print(candidates.groupby("region").agg(
    catalog_records=("id", "nunique"),
    unique_events=("event_id", "nunique"),
).to_string())

print(f"\nCandidate rows saved to: {OUTPUT}")
print(f"Unique source files: {candidates['file_name'].nunique()}")
print("\nFiles by region:")
print(candidates.groupby("region")["file_name"].nunique().to_string())
