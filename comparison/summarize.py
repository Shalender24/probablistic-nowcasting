"""Tables and figures from comparison/results/per_window.csv.  Run: python comparison/summarize.py [smoke]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent / "results"; TAG = "_smoke" if "smoke" in sys.argv else ""
TH, L4 = [16, 74, 133, 160, 181, 219], [15, 30, 45, 60]
M = ["Persistence", "ConvLSTM", "ConvLSTM-P", "ConvLSTM-PL", "EF-S", "EF-S-P", "EF-S-PL", "Earthformer"]
pd.set_option("display.width", 220, "display.max_columns", 50)


def load():
    d = pd.read_csv(R / f"per_window{TAG}.csv"); q = lambda a, b: np.where(b > 0, a / np.maximum(b, 1), 0.)
    for t in TH: h, m, f = (d[f"{k}{t}"] for k in "hmf"); d[f"csi{t}"], d[f"far{t}"], d[f"pod{t}"] = q(h, h + m + f), q(f, h + f), q(h, h + m)
    return d


def pooled(d):
    s = d.groupby("model").sum(numeric_only=True); o = pd.DataFrame({f"CSI{t}": s[f"h{t}"] / (s[f"h{t}"] + s[f"m{t}"] + s[f"f{t}"]) for t in TH})
    o.insert(0, "CSI-M", o.mean(axis=1)); o["MSE e-3"] = 1000 * d.groupby("model").mse.mean(); o["MAE"] = d.groupby("model").mae.mean()
    for t in (74, 133, 219): o[f"bias{t}"] = (s[f"h{t}"] + s[f"f{t}"]) / (s[f"h{t}"] + s[f"m{t}"])
    return o.loc[M]


def paired(d, a, b, col, l, n=10000):
    """Relative difference of a over b (%), 95% CI by day-clustered bootstrap, and share of storms where a is higher."""
    x = d[d.lead == l].groupby(["event_id", "day", "model"])[col].mean().unstack("model").reset_index("day")
    g = pd.factorize(x.day)[0]; G = g.max() + 1; S = np.stack([np.bincount(g, x[k], G) for k in (a, b)], 1)
    w = np.random.default_rng(0).multinomial(G, np.ones(G) / G, n) @ S; r = 100 * (w[:, 0] / w[:, 1] - 1)
    return {"a": a, "b": b, "metric": col, "lead": l, "mean_a": x[a].mean(), "mean_b": x[b].mean(), "diff%": 100 * (x[a].mean() / x[b].mean() - 1), "lo": np.quantile(r, .025), "hi": np.quantile(r, .975), "win%": 100 * (x[a] > x[b]).mean()}


def main():
    D = load(); print(pd.read_csv(R / "models.csv", index_col=0).round(2), "\n")
    for name, sel, grid in (("clean_256", True, 256), ("clean_384", True, 384), ("all_256", False, 256)):
        d = D[(D.grid == grid) & (D.clean | (not sel))]; print(f"===== {name}: {d.event_id.nunique()} storms, {d.day.nunique()} days, {len(d)//12//len(M)} windows")
        t = d[d.lead.isin(L4)].groupby(["model", "lead"])[["csi16", "csi74", "csi133", "far74", "pod74", "mae"]].mean().unstack("lead").loc[M]
        t.to_csv(R / f"table_ours_metric_{name}{TAG}.csv"); print(t[["csi16", "csi74", "csi133"]].round(3).to_string()); print(t[["far74", "pod74", "mae"]].round(3).to_string())
        p = pooled(d); p.to_csv(R / f"table_paper_metric_{name}{TAG}.csv"); print("\nPOOLED (paper's formula)\n", p.round(4).to_string(), "\n")
    d = D[(D.grid == 256) & D.clean]
    q = pd.DataFrame([paired(d, a, "Earthformer", c, l) for a in ("ConvLSTM-PL", "ConvLSTM-P", "EF-S-P") for c in ("csi16", "csi74", "csi133", "far74", "mae") for l in L4])
    q.to_csv(R / f"paired{TAG}.csv", index=False); print("PAIRED vs Earthformer (clean, 256)\n", q.round(3).to_string())
    print("\nBY REGION csi74\n", d[d.lead.isin([30, 60])].groupby(["region", "lead", "model"]).csi74.mean().unstack()[M].round(3).to_string())
    g = d.groupby(["model", "lead"]).mean(numeric_only=True); print("\nEF beats persistence at every lead:", all((g.loc["Earthformer"].mse < g.loc["Persistence"].mse) & (g.loc["Earthformer"].csi74 > g.loc["Persistence"].csi74)))
    # figure 1: skill against lead time
    sty = {"Persistence": ("#8a8a8a", ":"), "ConvLSTM": ("#2a6fbb", "-"), "ConvLSTM-PL": ("#c8102e", "-"), "EF-S-P": ("#128a6a", "--"), "Earthformer": ("#222222", "-")}
    f, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a, (c, n) in zip(ax, (("csi74", "CSI, VIL ≥ 74 (higher is better)"), ("csi133", "CSI, VIL ≥ 133 (higher is better)"), ("far74", "False alarm ratio, VIL ≥ 74 (lower is better)"), ("mae", "MAE (lower is better)"))):
        for k, (co, ls) in sty.items(): a.plot(g.loc[k].index, g.loc[k][c], ls, color=co, lw=2, label=k)
        a.set_title(n, fontsize=10); a.set_xlabel("Lead time (min)"); a.set_xticks([15, 30, 45, 60]); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False); a.set_ylim(0)
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False); f.tight_layout(rect=(0, .08, 1, 1)); f.savefig(R / f"fig_lead{TAG}.png", dpi=150); plt.close(f)
    # figure 2: maps, +30 and +60 min
    z = np.load(R / f"maps{TAG}.npz"); E = sorted({k.split("|")[0] for k in z}); C = ["truth", "Persistence", "ConvLSTM", "ConvLSTM-PL", "EF-S-P", "Earthformer"]
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cm = ListedColormap(["#f4f4f4", "#b8dcc8", "#4daf6a", "#f2d43d", "#f39c2c", "#e0452b", "#a01c5c", "#4b0f6b"]); nm = BoundaryNorm([0, 16, 45, 74, 133, 160, 181, 219, 256], 8)
    f, ax = plt.subplots(2 * len(E), 7, figsize=(15, 4.4 * len(E)), squeeze=False)
    for i, e in enumerate(E):
        for j, l in enumerate((30, 60)):
            for a, (n, im) in zip(ax[2 * i + j], [("input (0 min)", z[f"{e}|input"][0])] + [(c, z[f"{e}|{c}"][j]) for c in C]):
                s = a.imshow(im, cmap=cm, norm=nm, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
                if n != "input (0 min)": a.contour(z[f"{e}|truth"][j] >= 74, [.5], colors="k", linewidths=.7)
                if 2 * i + j == 0: a.set_title(n, fontsize=10)
            ax[2 * i + j, 0].set_ylabel(f"{e}\n+{l} min", fontsize=9)
    f.tight_layout(rect=(0, 0, .94, 1)); f.colorbar(s, cax=f.add_axes([.95, .3, .01, .4]), label="VIL"); f.savefig(R / f"fig_maps{TAG}.png", dpi=110)


if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); main()
