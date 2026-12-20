from pathlib import Path
import sys
import pandas as pd
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

MANIFEST_PATH = Path("data/raw/vil_files_to_download.csv")
DEST_ROOT = Path("data/raw/vil")
S3_BUCKET = "sevir"

if not MANIFEST_PATH.exists():
    sys.exit(f"Manifest not found: {MANIFEST_PATH}. Run select_vil_files.py first.")

manifest = pd.read_csv(MANIFEST_PATH)
if not {"s3_key", "file_name"}.issubset(manifest.columns):
    sys.exit("Manifest must contain s3_key and file_name columns.")

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
DEST_ROOT.mkdir(parents=True, exist_ok=True)

def human_size(n):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024

records = []
for _, row in manifest.iterrows():
    key, name = str(row["s3_key"]), str(row["file_name"])
    try:
        size = int(row["size_bytes"]) if pd.notna(row.get("size_bytes")) else None
    except (TypeError, ValueError):
        size = None
    if size is None:
        try:
            size = int(s3.head_object(Bucket=S3_BUCKET, Key=key)["ContentLength"])
        except Exception:
            pass
    records.append({"s3_key": key, "file_name": name, "size_bytes": size})

total_known = sum(r["size_bytes"] for r in records if r["size_bytes"] is not None)
unknown_sizes = sum(r["size_bytes"] is None for r in records)
already_bytes = 0
for r in records:
    dest = DEST_ROOT / r["file_name"]
    if dest.exists() and r["size_bytes"] is not None and dest.stat().st_size == r["size_bytes"]:
        already_bytes += r["size_bytes"]

byte_bar = tqdm(total=total_known, initial=already_bytes, desc="Overall bytes", unit="B",
                unit_scale=True, unit_divisor=1024)
file_bar = tqdm(total=len(records), desc="Files", unit="file")
success, skipped, failed = 0, 0, []

for r in records:
    key, name, expected = r["s3_key"], r["file_name"], r["size_bytes"]
    dest = DEST_ROOT / name
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        success += 1
        skipped += 1
        file_bar.update(1)
        file_bar.set_postfix(success=success, failed=len(failed))
        continue

    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()

    current_bar = tqdm(total=expected, desc=f"Current: {name}", unit="B",
                       unit_scale=True, unit_divisor=1024, leave=False)
    state = {"reported": 0}

    def callback(n):
        state["reported"] += n
        delta = state["reported"] - current_bar.n
        if delta > 0:
            current_bar.update(delta)
            byte_bar.update(delta)

    try:
        s3.download_file(Bucket=S3_BUCKET, Key=key, Filename=str(part), Callback=callback)
        actual = part.stat().st_size
        if expected is not None and actual != expected:
            raise IOError(f"Size mismatch: expected {expected}, got {actual}")
        part.replace(dest)
        success += 1
    except Exception as exc:
        failed.append((name, str(exc)))
        if part.exists():
            part.unlink()
    finally:
        current_bar.close()
        file_bar.update(1)
        file_bar.set_postfix(success=success, failed=len(failed))

file_bar.close()
byte_bar.close()

print("\nDownload summary")
print(f"Files listed: {len(records):,}")
print(f"Successful or already complete: {success:,}")
print(f"Skipped as already complete: {skipped:,}")
print(f"Failed: {len(failed):,}")
print(f"Known total size: {human_size(total_known)}")
print(f"Already complete at start: {human_size(already_bytes)}")
print(f"Files with unknown size: {unknown_sizes:,}")
print(f"Destination: {DEST_ROOT.resolve()}")
if failed:
    print("\nFailures:")
    for name, error in failed:
        print(f"- {name}: {error}")
    sys.exit(1)
