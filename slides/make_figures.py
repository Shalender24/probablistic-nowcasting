"""Generate every figure in slides/main.tex from the real data, checkpoints and metric CSVs.

Run from anywhere:  python slides/make_figures.py
Storms are looked up by EVENT ID. Do not use manifest h5_index with the local HDF5 file:
those row numbers refer to the cluster copy and point at different storms here.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import h5py, numpy as np, pandas as pd, torch, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from PIL import Image
from src.utils.config import load_checkpoint
from earthformer.model import EarthformerProbabilistic

OUT = ROOT / "slides/figures"
MET = ROOT / "outputs/metrics"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CRIM, BLUE, AMBER, GRAY, TEAL, INK = "#A6192E", "#2a78d6", "#e08a00", "#8a8f98", "#128a6a", "#1e1e1e"
T74, NAN = 74 / 254, "#e2e5ea"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa0a8", "axes.labelcolor": INK,
    "xtick.color": "#444", "ytick.color": "#444", "axes.linewidth": .7, "pdf.fonttype": 42, "savefig.dpi": 300})
# monotone-lightness radar map: white -> blue -> purple -> crimson
VIL = LinearSegmentedColormap.from_list("vil", [(0, "#ffffff"), (.06, "#eaf2fb"), (.29, "#74aee0"), (.42, "#2f6cb8"),
    (.55, "#7a3f9d"), (.70, "#c0203f"), (1, "#3a0410")])
VIL.set_bad(NAN)

CAT = pd.read_csv(ROOT / "data/raw/CATALOG.csv", low_memory=False)
CAT = CAT[CAT.img_type == "vil"].drop_duplicates("id").set_index("id")
H5 = h5py.File(ROOT / "data/processed/vil_fast_256.h5", "r")
POS = {x.decode(): i for i, x in enumerate(H5["id"][:])}
MAN = {s: pd.read_csv(ROOT / f"manifests/{s}.csv") for s in ("source_train", "source_val", "target_test")}


def event(eid):
    """(49,256,256) raw VIL with NaN for missing, looked up by id."""
    if eid in POS:
        a = H5["vil"][POS[eid]]
    else:
        c = CAT.loc[eid]
        with h5py.File(ROOT / "data/raw/vil" / c.file_name.split("/")[-1], "r") as h:
            assert h["id"][int(c.file_index)].decode() == eid
            a = h["vil"][int(c.file_index)]
    a = np.moveaxis(a, 2, 0).astype(np.float32)
    a[a == 255] = np.nan
    return a


def window(a, s):
    x = np.nan_to_num(a[s:s + 12]) / 254
    return torch.tensor(x[None, :, None], dtype=torch.float32, device=DEV)


def conv(name):
    m, _ = load_checkpoint(ROOT / f"outputs/checkpoints/{name}/best_checkpoint.pt", device=DEV)
    return m.eval()


def earth(folder, pat, cvae):
    c = yaml.safe_load(open(ROOT / "earthformer/config.yaml", encoding="utf-8"))["model"]
    m = EarthformerProbabilistic(in_frames=12, forecast_frames=12, in_channels=1, base_dim=c["base_dim"],
        latent_dim=c["latent_dim"], cuboid_size=tuple(c["cuboid_size"]), enc_depth=c["enc_depth"],
        dec_depth=c["dec_depth"], use_pattern_branch=pat, use_latent_cvae=cvae).to(DEV)
    ck = torch.load(ROOT / f"outputs/checkpoints/{folder}/best_model.pt", map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval()


def csi(p, t, th=74):
    ok = np.isfinite(t)
    a, b = (p >= th) & ok, (np.nan_to_num(t) >= th) & ok
    return (a & b).sum() / max(1, (a | b).sum())


def show(ax, img, title=None, contour=None, cmap=VIL, vmin=0, vmax=254, fs=8, bold=False):
    im = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    if contour is not None:
        ax.contour(np.nan_to_num(contour), [74], colors=INK, linewidths=.4)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#9aa0a8"); s.set_linewidth(.6)
    if title:
        ax.set_title(title, fontsize=fs, pad=3, fontweight="bold" if bold else "normal", color=INK)
    return im


def save(fig, n):
    fig.savefig(OUT / n, bbox_inches="tight", pad_inches=.02); plt.close(fig); print(n)


def frame_color(ax, c, w=1.8):
    for s in ax.spines.values():
        s.set_color(c); s.set_linewidth(w)


def filmstrip(eid="S855399"):
    a = event(eid); idx = [0, 5, 11, 14, 17, 23]; lab = ["$-$55 min", "$-$30 min", "now", "+15 min", "+30 min", "+60 min"]
    fig, ax = plt.subplots(1, 6, figsize=(7.2, 1.55)); fig.subplots_adjust(wspace=.06, left=0, right=.94)
    for x, i, l in zip(ax, idx, lab):
        im = show(x, a[i], l, fs=8.5, bold=True); frame_color(x, BLUE if i <= 11 else CRIM)
    p0, p2, p3, p5 = (ax[k].get_position() for k in (0, 2, 3, 5))
    for l, r, c, t in ((p0.x0, p2.x1, BLUE, "Input: what the radar saw (12 frames, 1 hour)"), (p3.x0, p5.x1, CRIM, "Target: what we must predict (12 frames, 1 hour)")):
        y = p0.y0 - .07
        fig.add_artist(plt.Line2D([l, r], [y, y], color=c, lw=2)); fig.text((l + r) / 2, y - .04, t, ha="center", va="top", fontsize=8.5, color=INK)
    cb = fig.colorbar(im, cax=fig.add_axes([.953, p0.y0, .012, p0.height])); cb.set_ticks([0, 74, 133, 254]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.4)
    save(fig, "fig_filmstrip.pdf")


def blur(m1, eid="S693426", f=35):
    a = event(eid); t = a[f]; pan = [(t, "What really happened", None)]
    for k in (2, 5, 11):
        with torch.no_grad(): p = m1(window(a, f - 12 - k))["pred_vil"][0, k, 0].cpu().numpy() * 254
        pan.append((np.where(np.isfinite(t), p, np.nan), f"Made {(k+1)*5} min earlier", p))
    n0 = np.nansum(t >= 133)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0)); fig.subplots_adjust(wspace=.06, left=0, right=.95)
    for x, (im, l, p) in zip(ax, pan):
        h = show(x, im, l, fs=8.5, bold=True)
        x.set_xlabel("heavy rain (VIL $\\geq$ 133): 100%" if p is None else f"heavy rain left: {100*np.nansum(im>=133)/n0:.0f}%", fontsize=8, labelpad=3)
    frame_color(ax[0], CRIM)
    p = ax[0].get_position(); cb = fig.colorbar(h, cax=fig.add_axes([.96, p.y0, .011, p.height])); cb.set_ticks([0, 74, 133, 254]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.4)
    save(fig, "fig_blur.pdf")


SRC, TGT = ["Kansas", "Colorado", "Florida"], ["North Carolina", "Iowa", "Tennessee"]


def regions():
    geo = json.load(open(ROOT / "slides/geo/us_states.json"))
    fig = plt.figure(figsize=(7.2, 2.75)); gs = fig.add_gridspec(2, 5, width_ratios=[1.35, 1.35, .95, .95, .95], wspace=.06, hspace=.22, left=0, right=1, top=.93, bottom=.02)
    ax = fig.add_subplot(gs[:, :2]); al = pd.concat(MAN.values()); k = np.cos(np.radians(38))
    for ft in geo["features"]:
        n = ft["properties"]["name"]
        if n in ("Alaska", "Hawaii", "Puerto Rico"): continue
        g = ft["geometry"]; polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        c = BLUE if n in SRC else CRIM if n in TGT else "#f1f3f5"
        for p in polys:
            xy = np.array(p[0]); xy[:, 0] *= k
            ax.add_patch(Polygon(xy, fc=c, ec="white" if c != "#f1f3f5" else "#c3c8ce", lw=.6, alpha=.9 if c != "#f1f3f5" else 1))
    for n, (x, y, dx, dy) in {"Kansas": (-98.4, 38.5, 0, 0), "Colorado": (-105.5, 39, 0, 0), "Florida": (-81.6, 28, 0, 0), "Iowa": (-93.4, 42, 0, 0), "Tennessee": (-86.3, 35.85, 0, 0), "North Carolina": (-79, 35.6, 0, 0)}.items():
        ne = (al.region == n).sum()
        off = {"Florida": (-97 * k + 5, 27.2), "Tennessee": (-91 * k - 3, 32.4), "North Carolina": (-76.5 * k + 2.4, 31.6)}.get(n)
        short = {"North Carolina": "N. Carolina"}.get(n, n); txt = f"{short}\n{ne}"
        if off: ax.annotate(txt, (x * k, y), off, ha="center", va="center", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", lw=.7, color="#555", shrinkB=0))
        else: ax.text(x * k, y, txt, ha="center", va="center", fontsize=6.3, color="white", fontweight="bold", linespacing=1.05)
    ax.set_xlim(-125 * k, -66 * k + 1); ax.set_ylim(23.5, 50); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Where we train and test (number of storms)", fontsize=8.5, fontweight="bold", pad=2)
    ax.scatter([], [], marker="s", s=40, c=BLUE, label="Source: train + validate"); ax.scatter([], [], marker="s", s=40, c=CRIM, label="Target: test only")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, -.12), fontsize=7.5, frameon=False, ncol=2, handletextpad=.2, columnspacing=.9)
    ex = {"Kansas": None, "Colorado": None, "Florida": None, "North Carolina": "S693426", "Iowa": "S835368", "Tennessee": "S779949"}
    tr = MAN["source_train"]
    for r, row in enumerate((SRC, TGT)):
        for c, n in enumerate(row):
            e = ex[n] or tr[tr.region == n].sample(40, random_state=5).event_id.pipe(lambda s: max(s, key=lambda q: score(q)))
            x = fig.add_subplot(gs[r, 2 + c]); show(x, event(e)[24], n, fs=8, bold=True); frame_color(x, BLUE if r == 0 else CRIM)
    save(fig, "fig_regions.pdf")


def score(q):  # pick an example with moderate coverage (about 20% of pixels in storm core)
    a = event(q)[24]; return -abs(np.nanmean(a >= 74) - .2) if np.isfinite(a).mean() > .99 else -9


def thresholds(eid="S693426"):
    a = event(eid)[24]; fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0)); fig.subplots_adjust(wspace=.06, left=0, right=.95)
    h = show(ax[0], a, "VIL radar image", bold=True, fs=8.5)
    ax[0].set_xlabel("values 0 to 254", fontsize=8, labelpad=3)
    for x, (th, n) in zip(ax[1:], ((16, "Any rain: VIL $\\geq$ 16"), (74, "Storm core: VIL $\\geq$ 74"), (133, "Heavy core: VIL $\\geq$ 133"))):
        show(x, np.where(a >= th, a, 0), n, bold=True, fs=8.5); x.set_xlabel(f"{100*np.nanmean(a>=th):.0f}% of this image", fontsize=8, labelpad=3)
    frame_color(ax[2], CRIM)
    p = ax[0].get_position(); cb = fig.colorbar(h, cax=fig.add_axes([.96, p.y0, .011, p.height])); cb.set_ticks([0, 16, 74, 133, 254]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.4)
    save(fig, "fig_thresholds.pdf")


def pattern(m3, eid="S693426", s=0, k=5):
    """Our model's two outputs (rain + storm-core mask) next to the truth."""
    a = event(eid); t = a[s + 12 + k]
    with torch.no_grad(): o = m3(window(a, s), sample_noise=False)
    p3, pm = o["pred_vil"][0, k, 0].cpu().numpy() * 254, torch.sigmoid(o["pred_pattern"][0, k, 0]).cpu().numpy()
    reds = LinearSegmentedColormap.from_list("r", ["#ffffff", "#f0b8bf", CRIM])
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.95)); fig.subplots_adjust(wspace=.06, left=0, right=.95)
    show(ax[0], t, "Truth: rain (VIL)", bold=True, fs=8.5)
    show(ax[1], (t >= 74).astype(float), "Truth: storm-core mask", cmap=reds, vmax=1, bold=True, fs=8.5)
    show(ax[2], p3, "Ours: rain head", bold=True, fs=8.5)
    h = show(ax[3], pm, "Ours: pattern head", cmap=reds, vmax=1, bold=True, fs=8.5)
    for x in ax[2:]: x.contour(np.nan_to_num(t), [74], colors=INK, linewidths=.4)
    p = ax[0].get_position(); cb = fig.colorbar(h, cax=fig.add_axes([.96, p.y0, .011, p.height])); cb.set_ticks([0, .5, 1]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.4)
    save(fig, "fig_pattern.pdf")


# The three models the deck compares. "Earthformer" is our own small version, trained with the
# same pattern + latent parts as Ours (regime E3 in the Earthformer metric CSVs).
MODELS = [("Baseline ConvLSTM", BLUE, "o", "-"), ("Ours", CRIM, "D", "-"),
          ("Earthformer", TEAL, "v", "--")]
REGTAB = None


def regtab():
    """Long table: region, model, threshold, lead_time_min, csi, mae, far.

    ConvLSTM per-region values are means of the per-sample rows (these reproduce the
    *_aggregated.csv files exactly); Earthformer values come from its own metric CSVs.
    'Seen avg' = all source-validation storms, 'Test avg' = all target storms.
    """
    global REGTAB
    if REGTAB is not None: return REGTAB
    rows = []; man = pd.concat([MAN["source_val"], MAN["target_test"]])[["event_id", "region"]].drop_duplicates("event_id")
    for split, avg in (("source_val", "Seen avg"), ("target_test", "Test avg")):
        for lab, key in (("Baseline ConvLSTM", "E1_convlstm_baseline"), ("Ours", "E3_probabilistic")):
            q = pd.read_csv(MET / f"{split}_{key}_per_sample.csv"); q = q[q.model == key].merge(man, on="event_id", how="left")
            assert q.region.notna().all()
            for keys, reg in ((["region", "threshold", "lead_time_min"], None), (["threshold", "lead_time_min"], avg)):
                g = q.groupby(keys)[["csi", "mae", "far"]].mean().reset_index(); g["model"] = lab
                if reg: g["region"] = reg
                rows.append(g)
    for f, avg in (("earthformer_source_val_metrics.csv", "Seen avg"), ("earthformer_comparison_metrics.csv", "Test avg")):
        e = pd.read_csv(MET / f); e["region"] = e.region.replace("ALL_TARGET_COMBINED", avg)
        for th in (16, 74, 133):
            g = e[e.regime == "E3"][["region", "lead_time_min", f"CSI_{th}", "MAE"]].rename(columns={f"CSI_{th}": "csi", "MAE": "mae"})
            g["model"], g["threshold"] = "Earthformer", th; rows.append(g)
    REGTAB = pd.concat(rows); REGTAB.to_csv(OUT / "region_table.csv", index=False)
    return REGTAB


def val(model, region, th=74, lt=30, col="csi"):
    T = regtab(); q = T[(T.model == model) & (T.region == region) & (T.threshold == th) & (T.lead_time_min == lt)]
    return float(q[col].iloc[0]) if len(q) else np.nan


def lines():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35)); fig.subplots_adjust(wspace=.3, top=.78, bottom=.17, left=.05, right=.99)
    L = [15, 30, 45, 60]
    for x, (col, t) in zip(ax, (("csi", "Storm-core CSI ($\\uparrow$ better)"), ("mae", "MAE ($\\downarrow$ better)"), ("far", "False alarm ratio ($\\downarrow$ better)"))):
        for n, c, m, ls in MODELS:
            v = [val(n, "Test avg", 74, l, col) for l in L]
            if np.all(np.isnan(v)): x.plot([], [], color=c, marker=m, ls=ls, lw=1.7, ms=4.5, label=n); continue
            x.plot(L, v, color=c, marker=m, ls=ls, lw=1.9 if n == "Ours" else 1.6, ms=4.5, mec="white", mew=.6, label=n, zorder=3 if n == "Ours" else 2)
        x.set_title(t, fontsize=8.5, fontweight="bold", loc="left"); x.set_xticks(L); x.set_xlabel("Lead time (min)", fontsize=8); x.grid(axis="y", color="#e6e8eb", lw=.6); x.set_axisbelow(True); x.tick_params(length=2)
    ax[2].text(.97, .05, "FAR not computed\nfor Earthformer", transform=ax[2].transAxes, ha="right", va="bottom", fontsize=6.8, color="#666")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc="upper center", frameon=False, fontsize=8, columnspacing=1.4, handlelength=2.2)
    save(fig, "fig_lines.pdf")


def maps(m1, m3, ef, eid="S693426", s=0):
    a = event(eid); x = window(a, s); torch.manual_seed(42)
    with torch.no_grad():
        P = {"Baseline ConvLSTM": m1(x)["pred_vil"][0, :, 0].cpu().numpy() * 254,
             "Ours": m3(x, sample_noise=False)["pred_vil"][0, :, 0].cpu().numpy() * 254,
             "Earthformer": ef(x, sample_noise=False)["forecast"][0, :, 0].cpu().numpy() * 254}
    col = {"Baseline ConvLSTM": BLUE, "Ours": CRIM, "Earthformer": TEAL}
    fig, ax = plt.subplots(2, 4, figsize=(5.4, 2.75)); fig.subplots_adjust(wspace=.05, hspace=.22, left=.035, right=.945, top=.9, bottom=.05)
    for r, k in enumerate((5, 11)):
        t = a[s + 12 + k]; show(ax[r, 0], t, "Truth" if r == 0 else None, fs=8, bold=True); frame_color(ax[r, 0], INK, 1.2)
        ax[r, 0].set_ylabel(f"+{(k+1)*5} min", fontsize=8.5, fontweight="bold")
        for c, (n, p) in enumerate(P.items(), 1):
            h = show(ax[r, c], p[k], n if r == 0 else None, fs=7.6, bold=True, contour=t); frame_color(ax[r, c], col[n], 1.4)
            ax[r, c].set_xlabel(f"CSI {csi(p[k], t):.2f}", fontsize=7.8, labelpad=2); print(n, k, round(csi(p[k], t), 3))
    cb = fig.colorbar(h, cax=fig.add_axes([.955, .1, .011, .75])); cb.set_ticks([0, 74, 133, 254]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.4)
    save(fig, "fig_maps.pdf")


def bars(x, groups, get, models, w=.26, label=("Baseline ConvLSTM", "Ours")):
    off = (np.arange(len(models)) - (len(models) - 1) / 2) * (w + .02)
    for j, (n, c, *_ ) in enumerate(models):
        v = [get(g, n) for g in groups]; b = x.bar(np.arange(len(groups)) + off[j], v, w, color=c, label=n)
        if n in label: x.bar_label(b, [f"{q:.2f}"[1:] for q in v], fontsize=6.4, padding=1.2, color=INK)
    x.grid(axis="y", color="#e6e8eb", lw=.6); x.set_axisbelow(True); x.tick_params(length=0); x.margins(y=.14)


def region_perf():
    """Storm-core CSI per region: seen (source validation) vs unseen (target test), then the averages."""
    G = ["Kansas", "Colorado", "Florida", "Seen avg", "North Carolina", "Iowa", "Tennessee", "Test avg"]
    lab = ["Kansas", "Colorado", "Florida", "Seen\naverage", "N. Carolina", "Iowa", "Tennessee", "Test\naverage"]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.05)); fig.subplots_adjust(hspace=.42, left=.045, right=.995, top=.86, bottom=.1)
    for x, lt in zip(ax, (30, 60)):
        for i in (3, 7): x.axvspan(i - .45, i + .45, color="#f1f3f5", zorder=0)
        x.axvline(3.5, color="#9aa0a8", lw=.8, ls="--")
        bars(x, G, lambda g, n: val(n, g, 74, lt), MODELS)
        x.set_xticks(range(len(G)), lab if lt == 60 else [""] * len(G), fontsize=7.6)
        x.set_title(f"Storm-core CSI at +{lt} min", fontsize=8.5, fontweight="bold", loc="left")
        x.set_ylim(0, .82 if lt == 30 else .62)
    for xx, t, c in ((1.5, "Seen regions (trained here)", BLUE), (5.5, "New regions (never seen)", CRIM)):
        ax[0].text(xx, .815, t, ha="center", va="top", fontsize=7.8, fontweight="bold", color=c)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", frameon=False, fontsize=7.8, columnspacing=1.3, handlelength=1, handletextpad=.4)
    save(fig, "fig_region_perf.pdf")


def intensity():
    """CSI by intensity threshold on all test storms, at +30 and +60 min."""
    ths = [16, 74, 133]
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.2), sharey=True); fig.subplots_adjust(wspace=.08, left=.06, right=.995, top=.8, bottom=.2)
    for x, lt in zip(ax, (30, 60)):
        bars(x, ths, lambda g, n: val(n, "Test avg", g, lt), MODELS, label=("Baseline ConvLSTM", "Ours", "Earthformer"))
        x.set_xticks(range(3), ["Any rain\n$\\geq$16", "Storm core\n$\\geq$74", "Heavy core\n$\\geq$133"], fontsize=7.6)
        x.set_title(f"+{lt} min", fontsize=8.5, fontweight="bold", loc="left")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc="upper center", frameon=False, fontsize=7.6, columnspacing=1.2, handlelength=1, handletextpad=.4)
    save(fig, "fig_intensity.pdf")


def vil_scale():
    """Horizontal VIL colour bar with the thresholds we use and what they mean."""
    fig, ax = plt.subplots(figsize=(7.2, .95)); fig.subplots_adjust(left=.01, right=.99, top=.62, bottom=.3)
    ax.imshow(np.linspace(0, 254, 512)[None], cmap=VIL, vmin=0, vmax=254, aspect="auto", extent=(0, 254, 0, 1))
    ax.set_yticks([]); ax.set_xlim(0, 254)
    for s in ax.spines.values(): s.set_visible(True); s.set_color("#9aa0a8"); s.set_linewidth(.6)
    kg = lambda x: (x - 2) / 90.66 if x <= 18 else np.exp((x - 83.9) / 38.9)   # SEVIR pixel -> kg/m^2
    T = [(16, "Light rain"), (74, "Storm core"), (133, "Heavy core"), (160, "Severe, hail possible")]
    ax.set_xticks([t for t, _ in T] + [0, 254], [f"{t}\n$\\approx${kg(t):.1f} kg/m$^2$" if t < 100 else f"{t}\n$\\approx${kg(t):.0f} kg/m$^2$" for t, _ in T] + ["0", "254\n$\\approx$80 kg/m$^2$"], fontsize=7.2)
    ax.tick_params(length=3, color="#555")
    for t, n in T:
        ax.axvline(t, color=INK, lw=.9)
        ax.text(t + {133: -2, 160: 2}.get(t, 0), 1.12, n, ha={133: "right", 160: "left"}.get(t, "center"), va="bottom", fontsize=7.8, fontweight="bold", color=CRIM if t == 74 else INK, transform=ax.get_xaxis_transform())
    save(fig, "fig_vil_scale.pdf")


def us_map(ax, fill, k=np.cos(np.radians(38)), lw=.6):
    geo = json.load(open(ROOT / "slides/geo/us_states.json"))
    for ft in geo["features"]:
        n = ft["properties"]["name"]
        if n in ("Alaska", "Hawaii", "Puerto Rico"): continue
        g = ft["geometry"]; polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        c = fill.get(n, "#eef0f3")
        for p in polys:
            xy = np.array(p[0]); xy[:, 0] *= k
            ax.add_patch(Polygon(xy, fc=c, ec="white" if n in fill else "#c3c8ce", lw=lw))
    ax.set_xlim(-125 * k, -66 * k + 1); ax.set_ylim(24, 50); ax.set_aspect("equal"); ax.axis("off")


CLIMATE = {  # short, factual descriptions of each region's setting and typical storms
    "Kansas": ("Great Plains", "Flat, semi-arid\ngrassland.\nSupercells, hail."),
    "Colorado": ("Plains + Rockies", "Dry; land 1.5 km+\nhigh. Storms start\nover mountains."),
    "Florida": ("Subtropical coast", "Very humid, warm.\nSea-breeze storms\nmost afternoons."),
    "North Carolina": ("Atlantic coast", "Humid; ocean east,\nmountains west.\nCoast + hill storms."),
    "Iowa": ("Midwest farm belt", "Humid and flat.\nLong squall lines,\noften at night."),
    "Tennessee": ("Inland valleys", "Humid and hilly.\nFast storm lines\nin the cool season."),
}


def core_share(n, k=30):
    """Mean share of pixels in storm core (VIL >= 74), frame 24, over k random storms of a region."""
    al = pd.concat(MAN.values()); ids = al[al.region == n].event_id.drop_duplicates().sample(k, random_state=1)
    v = [np.nanmean(a >= 74) for a in (event(e)[24] for e in ids)]
    return 100 * np.mean(v)


def climate():
    """Problem-2 figure: the six regions, each with a radar image, a locator map and its climate."""
    al = pd.concat(MAN.values()); ex = {}
    for n in SRC + TGT:
        ids = al[al.region == n].event_id.drop_duplicates().sample(30, random_state=11)
        ex[n] = max(ids, key=score)
    fig = plt.figure(figsize=(6.4, 3.05)); outer = fig.add_gridspec(2, 3, wspace=.08, hspace=.3, left=.0, right=1, top=.93, bottom=.01)
    for r, row in enumerate((SRC, TGT)):
        for c, n in enumerate(row):
            col = BLUE if r == 0 else CRIM
            g = outer[r, c].subgridspec(2, 2, width_ratios=[1, 1.08], height_ratios=[.62, 1.38], wspace=.06, hspace=.0)
            xr = fig.add_subplot(g[:, 0]); show(xr, event(ex[n])[24]); frame_color(xr, col, 1.6)
            xm = fig.add_subplot(g[0, 1]); us_map(xm, {n: col}, lw=.3)
            xt = fig.add_subplot(g[1, 1]); xt.axis("off")
            head, body = CLIMATE[n]
            xt.text(0, .97, head, fontsize=7.8, fontweight="bold", color=col, va="top")
            xt.text(0, .76, body, fontsize=7.1, color=INK, va="top", linespacing=1.2)
            xt.text(0, .0, f"core: {core_share(n):.0f}% of pixels", fontsize=6.9, color="#555", va="bottom", style="italic")
            p = xr.get_position(); fig.text(p.x0, p.y1 + .012, n + ("  (train)" if r == 0 else "  (test)"), fontsize=8.6, fontweight="bold", color=INK, va="bottom")
    save(fig, "fig_climate.pdf")


def thumbs(m3, eid="S693426", s=0):
    """Small radar tiles used inside the architecture diagram."""
    a = event(eid); k = 5; th = OUT / "thumbs"; th.mkdir(exist_ok=True)
    reds = LinearSegmentedColormap.from_list("r", ["#ffffff", "#f0b8bf", CRIM])
    with torch.no_grad(): o = m3(window(a, s), sample_noise=False)
    tiles = {f"in{i}": VIL(a[i] / 254) for i in (0, 4, 8, 11)}
    for j in (2, 5, 8, 11): tiles[f"out{j}"] = VIL(o["pred_vil"][0, j, 0].cpu().numpy())
    for j in (2, 5, 8, 11): tiles[f"pat{j}"] = reds(torch.sigmoid(o["pred_pattern"][0, j, 0]).cpu().numpy())
    for n, im in tiles.items(): Image.fromarray((np.flipud(im)[..., :3] * 255).astype(np.uint8)).save(th / f"{n}.png")


def logo():
    im = np.array(Image.open(OUT / "centered_uni_of_win.png").convert("RGBA"))
    im[265:, :, :3] = 255
    Image.fromarray(im).save(OUT / "centered_uni_of_win_white.png")


if __name__ == "__main__":
    want = set(sys.argv[1:])            # optional: names of figures to rebuild, e.g. lines maps
    run = lambda n: not want or n in want
    for f in (logo, filmstrip, thresholds, vil_scale, lines, region_perf, intensity, regions, climate):
        if run(f.__name__): f()
    if want & {"blur", "pattern", "thumbs", "maps"} or not want:
        m1, m3 = conv("E1_baseline"), conv("E3_probabilistic")
        if run("blur"): blur(m1)
        if run("pattern"): pattern(m3)
        if run("thumbs"): thumbs(m3)
        if run("maps"): maps(m1, m3, earth("earthformer_e3_probabilistic", True, True))
