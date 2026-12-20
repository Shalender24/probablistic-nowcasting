
import h5py
import pandas as pd
from pathlib import Path

h5_path = Path(
    "data/raw/vil/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5"
)
catalog_path = Path("data/raw/CATALOG.csv")

with h5py.File(h5_path, "r") as f:
    h5_ids = [
        x.decode("utf-8").strip()
        for x in f["id"][:]
    ]

catalog = pd.read_csv(catalog_path, low_memory=False)

# Match the catalog's file name to this HDF5 file.
file_name = "vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5"
records = catalog[
    (catalog["img_type"].str.upper() == "VIL")
    & (catalog["file_name"] == file_name)
].copy()

records["h5_id"] = records["id"].astype(str).str.strip()

h5_id_set = set(h5_ids)
catalog_id_set = set(records["h5_id"])

print("HDF5 IDs:", len(h5_ids))
print("Catalog records for file:", len(records))
print("Unique HDF5 IDs:", len(h5_id_set))
print("Catalog IDs matching HDF5:", len(h5_id_set & catalog_id_set))
print("HDF5 IDs missing from catalog:", len(h5_id_set - catalog_id_set))
print("Catalog IDs missing from HDF5:", len(catalog_id_set - h5_id_set))

print("\nSample HDF5 IDs:", h5_ids[:5])
print("Sample catalog IDs:", records["h5_id"].head().tolist())
