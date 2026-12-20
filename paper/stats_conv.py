"""Paired event-level comparison of ConvLSTM regimes from the cluster per-sample CSVs (day-clustered bootstrap)."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
K = {"E1": "E1_convlstm_baseline", "E2": "E2_pattern_aware", "E3": "E3_probabilistic"}
ov = pd.read_csv(ROOT / "paper/results/test_overlap.csv").set_index("event_id"); rng = np.random.default_rng(0); out = []
D = {}
for k, f in K.items():
    q = pd.read_csv(ROOT / f"outputs/metrics/target_test_{f}_per_sample.csv"); D[k] = q[q.model == f]
def ev(k, th, l, m): q = D[k]; return q[(q.threshold == th) & (q.lead_time_min == l)].groupby("event_id")[m].mean()
for th, m in ((74, "csi"), (133, "csi"), (74, "far"), (74, "mae"), (74, "pod")):
    for l in (15, 30, 45, 60):
        V = pd.DataFrame({k: ev(k, th, l, m) for k in K}).join(ov)
        days = V.day.unique(); G = [np.flatnonzero(V.day.values == d) for d in days]; n = np.array([len(g) for g in G])
        for a, b in (("E3", "E1"), ("E2", "E1"), ("E3", "E2")):
            d = (V[a] - V[b]).values; s = np.array([d[g].sum() for g in G]); sb = np.array([V[b].values[g].sum() for g in G])
            w = rng.integers(0, len(G), (10000, len(G))); bs = s[w].sum(1) / n[w].sum(1); rel = s[w].sum(1) / sb[w].sum(1)
            c = ~V.ov_train & ~V.ov_val
            out.append(dict(metric=f"{m}{th}", lead=l, cmp=f"{a}-{b}", diff=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), rel=100 * d.sum() / V[b].sum(), rlo=100 * np.quantile(rel, .025), rhi=100 * np.quantile(rel, .975), win=100 * (d > 0).mean(), rel_clean=100 * (V[a] - V[b])[c].sum() / V[b][c].sum(), n_clean=c.sum()))
o = pd.DataFrame(out); o.to_csv(ROOT / "paper/results/paired_conv.csv", index=False); print(o.round(4).to_string())
