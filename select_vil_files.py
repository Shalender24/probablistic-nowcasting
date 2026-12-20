from pathlib import Path
import sys
import pandas as pd
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

CATALOG_PATH = Path("data/raw/CATALOG.csv")
MANIFEST_PATH = Path("data/raw/vil_files_to_download.csv")
S3_BUCKET = "sevir"
S3_PREFIX = "data/vil/"  # Verify this prefix against the SEVIR version you use.
SAMPLE_FILE_COUNT = 3

if not CATALOG_PATH.exists():
    sys.exit(f"Catalog not found: {CATALOG_PATH}. Download CATALOG.csv first.")

# catalog = pd.read_csv(CATALOG_PATH)
catalog = pd.read_csv(CATALOG_PATH, low_memory=False)
print(f"Catalog rows: {len(catalog):,}")
print("Columns:", catalog.columns.tolist())

if "img_type" not in catalog.columns:
    sys.exit("No 'img_type' column. Inspect the catalog schema and update the filter.")
vil = catalog[catalog["img_type"].astype(str).str.upper().eq("VIL")].copy()

if "file_name" not in vil.columns:
    sys.exit("No 'file_name' column. Inspect the catalog schema and update the file column.")

unique_files = sorted(vil["file_name"].dropna().astype(str).unique())
selected_files = unique_files[:SAMPLE_FILE_COUNT]
print(f"VIL rows: {len(vil):,}; unique VIL files: {len(unique_files):,}")
print(f"Selected for initial test: {len(selected_files):,} files")

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
records = []
total_bytes = 0
unknown = 0

for name in tqdm(selected_files, desc="Checking remote sizes", unit="file"):
    name = name.lstrip("/")

    if name.startswith("data/vil/"):
        key = name
    elif name.startswith("vil/"):
        key = "data/" + name
    else:
        raise ValueError(f"Unexpected SEVIR file path: {name}")




    # key = name.lstrip("/")
    # if not key.startswith(S3_PREFIX):
    #     key = S3_PREFIX + key
    try:
        size = int(s3.head_object(Bucket=S3_BUCKET, Key=key)["ContentLength"])
        status = "ok"
        total_bytes += size
    except Exception as exc:
        size = None
        status = f"metadata_error: {type(exc).__name__}: {exc}"
        unknown += 1
    records.append({"file_name": name, "s3_key": key, "size_bytes": size, "status": status})

MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(records).to_csv(MANIFEST_PATH, index=False)

def human_size(n):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024

print("\nSelection summary")
print(f"Files selected: {len(selected_files):,}")
print(f"Files with known size: {len(selected_files)-unknown:,}")
print(f"Files with unknown size: {unknown:,}")
print(f"Estimated download size: {human_size(total_bytes)}")
print(f"Manifest: {MANIFEST_PATH}")
print("\nAvailable geographic columns:")
geo_cols = [c for c in ["llcrnrlat", "llcrnrlon", "urcrnrlat", "urcrnrlon",
                         "event_id", "file_name", "img_type"] if c in vil.columns]
print(vil[geo_cols].head().to_string(index=False) if geo_cols else "Expected geographic columns not found.")
print("\nThis is only a smoke-test sample, not the six-state subset.")
