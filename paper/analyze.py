"""Tables and statistics for the paper, from paper/results/per_window.csv. Writes paper/tables/*.tex and results/stats.txt."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; R, T = ROOT / "paper/results", ROOT / "paper/tables"
TAG = "_smoke" if "smoke" in sys.argv else ""
LEADS, TH = [15, 30, 45, 60], [16, 74, 133, 160]
NAME = {"E0": "Persistence", "C-E1": "ConvLSTM", "C-E2": "ConvLSTM-P", "C-E3": "ConvLSTM-PL", "T-E1": "EF-S", "T-E2": "EF-S-P", "T-E3": "EF-S-PL"}


def load():
    d = pd.read_csv(R / f"per_window{TAG}.csv")
    # the scored field: latent mean for ConvLSTM-PL; ensemble mean for Earthformer-S-PL (as in the original evaluation)
    e = d.model == "T-E3"
    for t in TH:
        for k in "hmf": d.loc[e, f"{k}{t}"] = d.loc[e, f"e{k}{t}"]
    d.loc[e, "mae"], d.loc[e, "mse"] = d.loc[e, "mae_ens"], d.loc[e, "mse_ens"]
    q = lambda a, b: np.where(b > 0, a / np.maximum(b, 1), 0.)
    for t in TH:
        h, m, f = (d[f"{k}{t}"] for k in "hmf")
        d[f"csi{t}"], d[f"far{t}"], d[f"pod{t}"] = q(h, h + m + f), q(f, h + f), q(h, h + m)
    ov = pd.read_csv(R / "test_overlap.csv").set_index("event_id"); vo = pd.read_csv(R / "val_overlap.csv").set_index("event_id")
    d["day"] = d.event_id.map(pd.concat([ov.day, vo.day])); d["ovl"] = d.event_id.map(pd.concat([ov.ov_train | ov.ov_val, vo.ov_train]))
    d["cover"] = d.event_id.map(ov["cover"]); d["space"] = d.event_id.map(ov.ov_space); return d


def boot(v, day, n=10000, seed=0):
    """Day-clustered bootstrap of the column means of v (events x cols); returns (n, cols)."""
    g = pd.factorize(day)[0]; G = g.max() + 1; S = np.stack([np.bincount(g, v[:, j], G) for j in range(v.shape[1])], 1); c = np.bincount(g, minlength=G)
    w = np.random.default_rng(seed).multinomial(G, np.ones(G) / G, n); return (w @ S) / (w @ c)[:, None]


def ev(d, m, col, l, split="target_test", sel=None):
    q = d[(d.model == m) & (d.lead == l) & (d.split == split)]
    if sel is not None: q = q[sel(q)]
    return q.groupby("event_id").agg(v=(col, "mean"), day=("day", "first"))


def rel(d, a, b, col, l, sel=None):
    A, B = ev(d, a, col, l, sel=sel), ev(d, b, col, l, sel=sel); s = boot(np.c_[A.v, B.v], A.day); r = 100 * (s[:, 0] / s[:, 1] - 1)
    return len(A), A.v.mean(), B.v.mean(), 100 * (A.v.mean() / B.v.mean() - 1), *np.quantile(r, [.025, .975]), 100 * (A.v > B.v).mean()


f3 = lambda x: f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}"


def main():
    d = load(); t = d[d.split == "target_test"]; M = list(NAME); g = t.groupby(["model", "lead"]).mean(numeric_only=True)
    # ---- Table: main results
    cols = [("csi16", 1), ("csi74", 1), ("csi133", 1), ("far74", -1), ("mae", -1)]; out = []
    for i, m in enumerate(M):
        if m in ("C-E1", "T-E1"): out.append(r"\midrule")
        row = [NAME[m]]
        for c, s in cols:
            for l in LEADS:
                x = g.loc[(m, l), c]
                if m == "T-E1" and c == "far74": row.append("--"); continue
                v = [round(g.loc[(k, l), c], 3 if c != "mae" else 4) for k in M if not (k == "T-E1" and c == "far74")]
                txt = f3(x) if c != "mae" else f"{x:.4f}"[1:]
                row.append(rf"\textbf{{{txt}}}" if round(x, 3 if c != "mae" else 4) == (max(v) if s > 0 else min(v)) else txt)
        out.append(" & ".join(row) + r" \\")
    (T / "main.tex").write_text("\n".join(out) + "\n")
    # ---- Table: per region
    out = []
    for rg in ("Iowa", "North Carolina", "Tennessee"):
        q = t[t.region == rg].groupby(["model", "lead"]).csi74.mean(); ne = t[t.region == rg].event_id.nunique()
        ms = ["E0", "C-E1", "C-E2", "C-E3", "T-E2", "T-E3"]
        for l in (30, 60):
            v = [round(q[m, l], 3) for m in ms]; out.append((rf"\multirow{{2}}{{*}}{{{rg} ({ne})}}" if l == 30 else "") + f" & {l} & " + " & ".join(rf"\textbf{{{f3(x)}}}" if x == max(v) else f3(x) for x in v) + r" \\")
        if rg != "Tennessee": out.append(r"\midrule")
    (T / "region.tex").write_text("\n".join(out) + "\n")
    # ---- Table: paired differences
    out = []
    for lab, a, b in (("P vs.\\ base", "C-E2", "C-E1"), ("PL vs.\\ base", "C-E3", "C-E1"), ("PL vs.\\ P", "C-E3", "C-E2")):
        for c, n in (("csi74", "CSI$_{74}$"), ("csi133", "CSI$_{133}$"), ("far74", "FAR$_{74}$")):
            cells = []
            for l in (30, 60):
                _, _, _, r, lo, hi, w = rel(d, a, b, c, l); sg = lo > 0 or hi < 0
                cells.append(rf"${r:+.1f}$ [${lo:+.1f}$, ${hi:+.1f}$]")
            out.append((rf"\multirow{{3}}{{*}}{{{lab}}}" if c == "csi74" else "") + f" & {n} & " + " & ".join(cells) + r" \\")
        if b != "C-E2": out.append(r"\midrule")
    (T / "paired.tex").write_text("\n".join(out) + "\n")
    # ---- Table: robustness to overlap
    out = []; S = [("All test storms", None), ("No space--time overlap", lambda q: ~q.ovl.astype(bool)), ("No shared ground", lambda q: ~q.space.astype(bool))]
    for n, s in S:
        c = []
        for l in (30, 60):
            N, a, b, r, lo, hi, w = rel(d, "C-E3", "C-E1", "csi74", l, s); print("OVERLAP", n, l, N, round(b, 4), round(a, 4), round(r, 2)); c.append(rf"${r:+.1f}$ [${lo:+.1f}$, ${hi:+.1f}$]")
        out.append(f"{n} & {N} & " + " & ".join(c) + r" \\")
    (T / "overlap.tex").write_text("\n".join(out) + "\n")
    # ---- object metrics
    print("OBJECT"); 
    for k in ("E2_pattern_aware", "E3_probabilistic"):
        o = pd.read_csv(ROOT / f"outputs/metrics/target_test_{k}_object_metrics.csv"); print(k, len(o)); print(o.groupby("lead_time_min").mean(numeric_only=True).drop(columns=["lead_time_frame", "start_frame"]).round(3).to_string())
        m = o[o.num_matches > 0]; print("matched-only dist/area", m.groupby("lead_time_min")[["mean_centroid_distance", "mean_area_error"]].mean().round(2).to_string()); print("overall", o.mean(numeric_only=True).round(3).to_dict())
    # ---- generalisation gap with CIs
    print("\nGAP (source val - target) csi74")
    for m in M:
        for l in LEADS:
            A, B = ev(d, m, "csi74", l, "source_val"), ev(d, m, "csi74", l); s = boot(A[["v"]].values, A.day, seed=1) - boot(B[["v"]].values, B.day, seed=2)
            c = ev(d, m, "csi74", l, "source_val", lambda q: ~q.ovl.astype(bool)); cb = ev(d, m, "csi74", l, sel=lambda q: ~q.ovl.astype(bool))
            print(NAME[m], l, f"{A.v.mean():.4f} {B.v.mean():.4f} gap {A.v.mean()-B.v.mean():+.4f} [{np.quantile(s,.025):+.4f},{np.quantile(s,.975):+.4f}]  clean gap {c.v.mean()-cb.v.mean():+.4f} (n {len(c)},{len(cb)})")
    print("\nSKILL by region (csi74)"); print(d.groupby(["split", "region", "model", "lead"]).csi74.mean().unstack(["model"]).round(3).to_string())
    print("\nMAIN"); print(g[[f"csi{x}" for x in TH] + ["far74", "far133", "pod74", "mae"]].round(4).to_string())
    print("\nBASE RATE", (t[t.model == "E0"][[f"h{x}" for x in TH]].values + t[t.model == "E0"][[f"m{x}" for x in TH]].values).sum(0) / t[t.model == "E0"].n_valid.sum())
    print("\nAREA BIAS (sum pred / sum obs)"); s = t.groupby(["model", "lead"]).sum(numeric_only=True)
    print(pd.DataFrame({x: (s[f"h{x}"] + s[f"f{x}"]) / (s[f"h{x}"] + s[f"m{x}"]) for x in TH}).round(3).to_string())
    print("\nPOOLED CSI"); print(pd.DataFrame({x: s[f"h{x}"] / (s[f"h{x}"] + s[f"m{x}"] + s[f"f{x}"]) for x in TH}).round(4).to_string())
    print("\nSPREAD/SKILL"); 
    for m in ("C-E3", "T-E3"):
        q = t[t.model == m].groupby("lead"); sp, sk = np.sqrt(q["var"].mean() * 11 / 10), np.sqrt(q.mse_ens.mean()); print(NAME[m], (sp / sk).round(4).to_dict(), "spread", sp.round(4).to_dict(), "crps", q.crps.mean().round(4).to_dict(), "mae ens", q.mae_ens.mean().round(4).to_dict())
    print("\nEXTRA PAIRED")
    for a, b in (("C-E2", "C-E1"), ("C-E3", "C-E1"), ("C-E3", "C-E2"), ("C-E1", "T-E2"), ("C-E2", "T-E2"), ("C-E3", "T-E2"), ("T-E3", "T-E2")):
        for c in ("csi16", "csi74", "csi133", "csi160", "far74", "mae"):
            for l in LEADS: print(a, b, c, l, "n%d %.4f %.4f  %+.1f%% [%+.1f,%+.1f] win %.1f" % rel(d, a, b, c, l))
    print("\nSTRATA P vs base");
    for n, s in S: print(n, [tuple(np.round(rel(d, "C-E2", "C-E1", "csi74", l, s), 3)) for l in (30, 60)])


if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); main()
