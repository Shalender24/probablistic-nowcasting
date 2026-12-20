"""Find target-test storms whose 384 km patch overlaps a source (train/val) patch in space AND time."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data/raw/CATALOG.csv", low_memory=False); c = c[c.img_type == "vil"].drop_duplicates("id").set_index("id")
def load(s):
    m = pd.read_csv(ROOT / f"manifests/{s}.csv").set_index("event_id").join(c); m["t"] = pd.to_datetime(m.time_utc)
    # SEVIR grid: Lambert azimuthal equal area, lat0=38, lon0=-98, R=6370997 m
    R, p0, l0 = 6370997., np.radians(38), np.radians(-98); p, l = np.radians(m.llcrnrlat), np.radians(m.llcrnrlon)
    k = np.sqrt(2 / (1 + np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0)))
    m["x"] = R * k * np.cos(p) * np.sin(l - l0) / 1e3; m["y"] = R * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l - l0)) / 1e3
    off = m.minute_offsets.str.split(":"); m["a"] = m.t + pd.to_timedelta(off.str[0].astype(int), "min"); m["b"] = m.t + pd.to_timedelta(off.str[-1].astype(int), "min")
    return m
tr, va, te = (load(s) for s in ("source_train", "source_val", "target_test"))
print(tr.proj.iloc[0], (tr.b - tr.a).describe()[["min", "max"]].to_dict())
def hit(A, B, time=True):
    dx = np.abs(A.x.values[:, None] - B.x.values); dy = np.abs(A.y.values[:, None] - B.y.values); s = (dx < 384) & (dy < 384)
    if time: s &= (A.a.values[:, None] <= B.b.values) & (A.b.values[:, None] >= B.a.values)
    return s, np.where(s, (384 - dx) * (384 - dy) / 384 ** 2, 0)
st, f = hit(te, tr); sv, fv = hit(te, va); sp, _ = hit(te, tr, False)
te["ov_train"], te["ov_val"], te["ov_space"], te["ov_frac"] = st.any(1), sv.any(1), sp.any(1), f.max(1)
v, _ = hit(va, tr); va["ov_train"] = v.any(1)
print("test∩train", te.ov_train.sum(), "test∩(train|val)", (te.ov_train | te.ov_val).sum(), "spatial only", te.ov_space.sum(), "median area frac", te.ov_frac[te.ov_train].median(), te.ov_frac.max())
print(te.groupby("region")[["ov_train", "ov_space"]].sum()); print("val∩train", va.ov_train.sum(), len(va))
print("distinct test days", te.t.dt.date.nunique(), "year", te.t.dt.year.value_counts().to_dict(), "months", te.t.dt.month.value_counts().sort_index().to_dict())
te["day"] = te.t.dt.date
te[["region", "day", "event_type", "ov_train", "ov_val", "ov_space", "ov_frac"]].to_csv(ROOT / "paper/results/test_overlap.csv"); va[["region", "ov_train"]].to_csv(ROOT / "paper/results/val_overlap.csv")
# ---- sanity check of the projection, and geographic coverage of each test patch by the union of training patches
R, p0, l0 = 6370997., np.radians(38), np.radians(-98); p, l = np.radians(te.urcrnrlat), np.radians(te.urcrnrlon)
k = np.sqrt(2 / (1 + np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0)))
print("patch width from corners (km):", (R * k * np.cos(p) * np.sin(l - l0) / 1e3 - te.x).describe()[["min", "max"]].round(2).to_dict())
g = (np.arange(32) + .5) * 12; cov = []
S = pd.concat([tr, va])
for r in te.itertuples():
    X, Y = np.meshgrid(r.x + g, r.y + g); m = np.zeros_like(X, bool)
    for x, y in zip(S.x.values, S.y.values):
        if abs(x - r.x) < 384 and abs(y - r.y) < 384: m |= (X >= x) & (X < x + 384) & (Y >= y) & (Y < y + 384)
    cov.append(m.mean())
te["cover"] = cov; print("coverage by any source patch:", te.cover.describe().round(3).to_dict(), "zero:", (te.cover == 0).sum()); print(te.groupby("region").cover.agg(["mean", lambda s: (s == 0).sum()]))
te[["region", "day", "event_type", "ov_train", "ov_val", "ov_space", "ov_frac", "cover"]].to_csv(ROOT / "paper/results/test_overlap.csv")
ll = pd.DataFrame(dict(dt=[abs((a - te.t).dt.total_seconds()).min() / 3600 for a in tr.t])); print("ok")
va["day"] = va.t.dt.date; va[["region", "day", "ov_train"]].to_csv(ROOT / "paper/results/val_overlap.csv")
