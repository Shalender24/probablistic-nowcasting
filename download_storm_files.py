"""Download SEVIR Storm Events VIL HDF5 files for all 6 regions across 2017-2019.
Connects anonymously to the public SEVIR S3 bucket.
"""

from pathlib import Path
import sys
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

DEST_ROOT = Path("data/raw/vil")
S3_BUCKET = "sevir"

FILES_TO_DOWNLOAD = [
    {
        "s3_key": "data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5",
    },
    {
        "s3_key": "data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5",
    },
    {
        "s3_key": "data/vil/2018/SEVIR_VIL_STORMEVENTS_2018_0101_0630.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2018_0101_0630.h5",
    },
    {
        "s3_key": "data/vil/2018/SEVIR_VIL_STORMEVENTS_2018_0701_1231.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2018_0701_1231.h5",
    },
    {
        "s3_key": "data/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0101_0630.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2019_0101_0630.h5",
    },
    {
        "s3_key": "data/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5",
        "file_name": "SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5",
    },
]

DEST_ROOT.mkdir(parents=True, exist_ok=True)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

def main():
    print("=" * 60)
    print("SEVIR Storm Events Downloader (2017 - 2019)")
    print(f"Destination folder: {DEST_ROOT.resolve()}")
    print("=" * 60)

    # 0. Download CATALOG.csv if missing
    catalog_path = Path("data/raw/CATALOG.csv")
    candidates_path = Path("data/raw/region_event_candidates.csv")
    if not catalog_path.exists():
        print("Downloading CATALOG.csv from SEVIR S3 bucket (~33 MB)...")
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(S3_BUCKET, "CATALOG.csv", str(catalog_path))
        print("CATALOG.csv downloaded successfully.")

    if not candidates_path.exists() and catalog_path.exists():
        print("Generating region_event_candidates.csv...")
        import subprocess
        subprocess.run([sys.executable, "select_region_events.py"], check=True)

    # First fetch expected sizes from S3
    print("Fetching remote file sizes from S3...")
    for item in FILES_TO_DOWNLOAD:
        try:
            head = s3.head_object(Bucket=S3_BUCKET, Key=item["s3_key"])
            item["size_bytes"] = int(head["ContentLength"])
        except Exception as e:
            print(f"Warning: could not fetch size for {item['s3_key']}: {e}")
            item["size_bytes"] = None

    total_bytes = sum(i["size_bytes"] for i in FILES_TO_DOWNLOAD if i["size_bytes"])
    print(f"Total archive size: {total_bytes / (1024**3):.2f} GB across 6 files")

    for i, item in enumerate(FILES_TO_DOWNLOAD, 1):
        target = DEST_ROOT / item["file_name"]
        expected_size = item["size_bytes"]
        name = item["file_name"]

        print(f"\n[{i}/{len(FILES_TO_DOWNLOAD)}] {name}")

        if target.exists():
            actual_size = target.stat().st_size
            if expected_size is not None and actual_size == expected_size:
                print(f"  -> Already exists and verified ({actual_size / (1024**3):.2f} GB). Skipping.")
                continue
            else:
                print(f"  -> File exists but size mismatch (Local: {actual_size}, Remote: {expected_size}). Re-downloading.")

        part_file = target.with_suffix(target.suffix + ".part")
        if part_file.exists():
            part_file.unlink()

        pbar = tqdm(
            total=expected_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading",
            leave=True,
        )

        def make_callback(bar):
            def callback(bytes_transferred):
                bar.update(bytes_transferred)
            return callback

        try:
            s3.download_file(
                Bucket=S3_BUCKET,
                Key=item["s3_key"],
                Filename=str(part_file),
                Callback=make_callback(pbar),
            )
            pbar.close()

            # Verify size
            if expected_size is not None and part_file.stat().st_size != expected_size:
                raise IOError(f"Downloaded size {part_file.stat().st_size} does not match expected {expected_size}")

            part_file.replace(target)
            print(f"  -> Successfully downloaded and saved to {target.name}")
        except Exception as e:
            pbar.close()
            if part_file.exists():
                part_file.unlink()
            print(f"  -> ERROR downloading {name}: {e}")

    print("\n" + "=" * 60)
    print("Download process complete! Current files in data/raw/vil/:")
    for f in DEST_ROOT.glob("*.h5"):
        print(f"  - {f.name}: {f.stat().st_size / (1024**3):.2f} GB")
    print("=" * 60)

if __name__ == "__main__":
    main()
