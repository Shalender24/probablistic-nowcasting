
import pandas as pd
from pathlib import Path

catalog_path = Path("data/raw/CATALOG.csv")

df = pd.read_csv(catalog_path, low_memory=False)
vil = df[df["img_type"].str.upper() == "VIL"].copy()

# Count catalog records and unique events in each file
summary = (
    vil.groupby("file_name")
    .agg(
        catalog_rows=("id", "count"),
        unique_events=("event_id", "nunique"),
        min_lat=("llcrnrlat", "min"),
        max_lat=("urcrnrlat", "max"),
        min_lon=("llcrnrlon", "min"),
        max_lon=("urcrnrlon", "max"),
    )
    .reset_index()
    .sort_values("file_name")
)

print(summary.to_string(index=False))

output_path = Path("data/raw/vil_catalog_summary.csv")
summary.to_csv(output_path, index=False)
print(f"\nSaved summary to: {output_path}")
