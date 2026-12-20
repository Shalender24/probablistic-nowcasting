"""All result figures for the paper. Colour = training regime, line style = backbone."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "paper")]
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from analyze import load, NAME, LEADS, R
import slides.make_figures as S   # data/model loaders; imported before rcParams so its style does not leak
OUT = ROOT / "paper/figures"; COL, FULL = 3.5, 7.16
BLUE, AMBER, CRIM, GRAY, INK = "#2a78d6", "#e08a00", "#a6192e", "#8a8f98", "#1e1e1e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#777",
    "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "savefig.dpi": 300})
ST = {"E0": (GRAY, "-", "x"), "C-E1": (BLUE, "-", "o"), "C-E2": (AMBER, "-", "s"), "C-E3": (CRIM, "-", "D"), "T-E1": (BLUE, "--", "o"), "T-E2": (AMBER, "--", "s"), "T-E3": (CRIM, "--", "D")}
VIL = LinearSegmentedColormap.from_list("vil", [(0, "#ffffff"), (.06, "#eaf2fb"), (.29, "#74aee0"), (.42, "#2f6cb8"), (.55, "#7a3f9d"), (.70, "#c0203f"), (1, "#3a0410")]); VIL.set_bad("#e2e5ea")


def save(f, n): f.savefig(OUT / n, bbox_inches="tight", pad_inches=.015); plt.close(f); print(n)
def grid(x): x.grid(axis="y", color="#e4e6ea", lw=.5); x.set_axisbelow(True)
def line(x, m, X, Y, **k):
    c, ls, mk = ST[m]; x.plot(X, Y, color=c, ls=ls, marker=mk, ms=3.6, lw=1.3, mec=c if mk == "x" else "white", mew=.9 if mk == "x" else .5, label=NAME[m], **k)


def lead(d):
    g = d[d.split == "target_test"].groupby(["model", "lead"]).mean(numeric_only=True); f, ax = plt.subplots(1, 4, figsize=(FULL, 1.75)); f.subplots_adjust(wspace=.3)
    for x, (c, t) in zip(ax, (("csi74", "(a) CSI$_{74}$, storm core"), ("csi133", "(b) CSI$_{133}$, heavy core"), ("far74", "(c) FAR$_{74}$"), ("mae", "(d) MAE"))):
        for m in NAME:
            if m == "T-E1" and c == "far74": continue
            line(x, m, LEADS, [g.loc[(m, l), c] for l in LEADS])
        x.set_title(t, loc="left"); x.set_xticks(LEADS); x.set_xlabel("Lead time (min)", labelpad=1); grid(x)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=7, loc="lower center", bbox_to_anchor=(.5, .93), frameon=False, handlelength=2.3, columnspacing=1.1, handletextpad=.4)
    save(f, "fig_lead.pdf")


def region(d):
    RG = ["Kansas", "Colorado", "Florida", "Iowa", "North Carolina", "Tennessee"]; g = d.groupby(["region", "model", "lead"]).csi74.mean()
    f, ax = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True); f.subplots_adjust(wspace=.07)
    for x, l, t in zip(ax, (30, 60), "ab"):
        x.axhspan(2.5, 5.5, color="#f3f4f6", zorder=0)
        for i, r in enumerate(RG):
            ms = ["E0", "C-E1", "T-E2", "C-E2", "C-E3"]; v = [g[r, m, l] for m in ms]; x.plot([min(v), max(v)], [i, i], color="#cfd3d8", lw=1, zorder=1)
            for m, q in zip(ms, v):
                c, ls, mk = ST[m]; x.scatter(q, i, s=17, marker=mk, color="white" if ls == "--" else c, edgecolors=None if mk == "x" else (c if ls == "--" else "white"), linewidths=1 if mk == "x" or ls == "--" else .4, zorder=3)
        x.set_title(f"({t}) CSI$_{{74}}$ at +{l} min", loc="left"); x.set_yticks(range(6), RG); x.grid(axis="x", color="#e4e6ea", lw=.5); x.set_axisbelow(True); x.tick_params(axis="y", length=0)
    ax[0].invert_yaxis(); ax[1].text(.985, .02, "shaded: target regions", transform=ax[1].transAxes, ha="right", va="bottom", fontsize=6, color="#555")
    H = [Line2D([], [], ls="", marker=ST[m][2], ms=4, color=ST[m][0], mfc="white" if ST[m][1] == "--" else ST[m][0], label=NAME[m]) for m in ("E0", "C-E1", "C-E2", "C-E3", "T-E2")]
    f.legend(handles=H, ncol=3, loc="lower center", bbox_to_anchor=(.45, .95), frameon=False, handletextpad=.1, columnspacing=.9); save(f, "fig_region.pdf")


def blur(d):
    P = np.load(R / f"psd{TAG}.npz"); f, ax = plt.subplots(1, 2, figsize=(COL, 1.75)); f.subplots_adjust(wspace=.36); k = np.arange(1, 129); wl = 384 / k
    for m in ("C-E1", "C-E2", "C-E3", "T-E2", "T-E3 mean"):
        y = P[m][3, 1:129] / P["truth"][3, 1:129]; mm = m.split()[0]; ax[0].plot(wl, y, color=ST[mm][0], ls=ST[mm][1], lw=1.2); print("psd", m, {int(384 / q): round(float(P[m][3, q] / P["truth"][3, q]), 3) for q in (4, 12, 24, 48)})
    ax[0].axhline(1, color=INK, lw=.6, ls=":"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(384, 6); ax[0].set_ylim(3e-2, 2); ax[0].set_xticks([300, 100, 30, 10], ["300", "100", "30", "10"]); ax[0].minorticks_off()
    ax[0].set_xlabel("Wavelength (km)", labelpad=1); ax[0].set_title("(a) Power / observed", loc="left"); grid(ax[0])
    s = d[d.split == "target_test"].groupby(["model", "lead"]).sum(numeric_only=True)
    for m in ("C-E1", "C-E2", "C-E3", "T-E2", "T-E3"): line(ax[1], m, LEADS, [(s.loc[(m, l), "h133"] + s.loc[(m, l), "f133"]) / (s.loc[(m, l), "h133"] + s.loc[(m, l), "m133"]) for l in LEADS])
    ax[1].axhline(1, color=INK, lw=.6, ls=":"); ax[1].set_ylim(0, None); ax[1].set_xticks(LEADS); ax[1].set_xlabel("Lead time (min)", labelpad=1); ax[1].set_title("(b) Heavy area / observed", loc="left"); grid(ax[1])
    h, l = ax[1].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(.5, .95), frameon=False, handlelength=2, columnspacing=.9, handletextpad=.4); save(f, "fig_blur.pdf")


def training():
    f, ax = plt.subplots(1, 2, figsize=(COL, 1.5), sharey=True); f.subplots_adjust(wspace=.08); L = ROOT / "outputs/logs"
    for x, t, S in ((ax[0], "(a) ConvLSTM", (("C-E1", "E1_baseline"), ("C-E2", "E2_pattern_aware"), ("C-E3", "E3_probabilistic"))), (ax[1], "(b) EF-S", (("T-E1", "earthformer_e1_baseline"), ("T-E2", "earthformer_e2_pattern_aware"), ("T-E3", "earthformer_e3_probabilistic")))):
        for m, n in S:
            q = pd.read_csv(L / n / "train_log.csv"); b = q.val_loss.idxmin(); x.plot(q.epoch, q.val_forecast_loss, color=ST[m][0], lw=1.1, label=["no pattern loss", "+ pattern (P)", "+ pattern + latent (PL)"][int(m[-1]) - 1]); x.plot(q.epoch[b], q.val_forecast_loss[b], marker="v", ms=4.5, color=ST[m][0], mec="white", mew=.5)
            print(m, "best epoch", q.epoch[b], "val mae", round(q.val_forecast_loss[b], 4), "train mae", round(q.train_forecast_loss[b], 4), "epochs", len(q))
        x.set_title(t, loc="left"); x.set_xlabel("Epoch", labelpad=1); grid(x); x.set_ylim(.035, .108)
    ax[0].set_ylabel("Validation MAE"); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(.5, .94), frameon=False, handlelength=1.6, columnspacing=1.1); save(f, "fig_training.pdf")


def show(x, im, cmap=VIL, vmax=254, contour=None):
    h = x.imshow(im, origin="lower", cmap=cmap, vmin=0, vmax=vmax, interpolation="bilinear")
    if contour is not None: x.contour(np.nan_to_num(contour), [74], colors=INK, linewidths=.35)
    x.set_xticks([]); x.set_yticks([])
    for s in x.spines.values(): s.set_visible(True); s.set_linewidth(.5)
    return h


def domain():
    """Map of the six regions plus one sample frame each (storm with core share closest to 20% among 30 random ones)."""
    SRC, TGT = ["Kansas", "Colorado", "Florida"], ["Iowa", "North Carolina", "Tennessee"]; geo = json.load(open(ROOT / "slides/geo/us_states.json")); k = np.cos(np.radians(38)); al = pd.concat(S.MAN.values())
    f = plt.figure(figsize=(FULL, 2.0)); gs = f.add_gridspec(2, 7, width_ratios=[1.3, 1.3, 1.3, .12, 1, 1, 1], wspace=.06, hspace=.2); x = f.add_subplot(gs[:, :3])
    for ft in geo["features"]:
        n = ft["properties"]["name"]; g = ft["geometry"]
        if n in ("Alaska", "Hawaii", "Puerto Rico"): continue
        c = BLUE if n in SRC else CRIM if n in TGT else "#f1f3f5"
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            xy = np.array(p[0]); xy[:, 0] *= k; x.add_patch(Polygon(xy, fc=c, ec="white" if n in SRC + TGT else "#bfc4ca", lw=.5))
    for n, (a, b, o) in {"Kansas": (-98.4, 38.5, 0), "Colorado": (-105.5, 39, 0), "Iowa": (-93.4, 42, 0), "Florida": (-81.6, 28, (-72.5, 25.2)), "Tennessee": (-86.3, 35.85, (-91.5, 31.2)), "North Carolina": (-79, 35.6, (-72, 31.6))}.items():
        t = f"{n.replace('North', 'N.')}\n{(al.region == n).sum()}"
        if o: x.annotate(t, (a * k, b), (o[0] * k, o[1]), ha="center", va="center", fontsize=7, arrowprops=dict(arrowstyle="-", lw=.5, color="#555", shrinkB=0))
        else: x.text(a * k, b, t, ha="center", va="center", fontsize=5.4 if n == "Colorado" else 6.2, color="white", fontweight="bold")
    x.set_xlim(-125 * k, -66 * k); x.set_ylim(24, 50); x.set_aspect("equal"); x.axis("off"); x.set_title("(a) Source (blue) and target (red) regions, storms per region", loc="left")
    for r, row in enumerate((SRC, TGT)):
        for c, n in enumerate(row):
            e = max(al[al.region == n].event_id.drop_duplicates().sample(30, random_state=11), key=S.score); y = f.add_subplot(gs[r, 4 + c]); h = show(y, S.event(e)[24]); y.set_title(("(b) " if r + c == 0 else "") + n, fontsize=7.5, pad=2)
            for s in y.spines.values(): s.set_color(BLUE if r == 0 else CRIM); s.set_linewidth(1.2)
    cb = f.colorbar(h, cax=f.add_axes([.91, .13, .009, .72])); cb.set_ticks([0, 74, 133, 254]); cb.outline.set_linewidth(.3); cb.ax.set_title("VIL", fontsize=7, pad=3); save(f, "fig_domain.pdf")


def pick(d):
    """Test storm window whose ConvLSTM-PL gain at +60 is closest to the median, among windows with 10-30% storm-core area."""
    q = d[(d.split == "target_test") & (d.lead == 60)]; b, p = (q[q.model == m].set_index(["event_id", "start"]) for m in ("C-E1", "C-E3")); sh = (b.h74 + b.m74) / b.n_valid; g = (p.csi74 - b.csi74); ok = sh.between(.1, .3) & (b.n_valid == 65536) & ~b.ovl.astype(bool)
    i = (g[ok] - g.median()).abs().idxmin(); print("picked", i, "gain", g[i], "median", g.median()); return i


def maps(d):
    import torch
    eid, s = pick(d); a = S.event(eid); x = S.window(a, s); torch.manual_seed(42); e1, e2 = S.conv("E1_baseline"), S.conv("E2_pattern_aware"); e3 = S.conv("E3_probabilistic"); t2, t3 = S.earth("earthformer_e2_pattern_aware", True, False), S.earth("earthformer_e3_probabilistic", True, True); c = lambda z: z[0, :, 0].cpu().numpy() * 254
    with torch.no_grad():
        CE, TE = np.stack([c(e3(x, sample_noise=True)["pred_vil"]) for _ in range(10)]), np.stack([c(t3(x, sample_noise=True)["forecast"]) for _ in range(10)])
        P = {"E0": np.repeat(np.nan_to_num(a[s + 11])[None], 12, 0), "C-E1": c(e1(x)["pred_vil"]), "C-E2": c(e2(x)["pred_vil"]), "C-E3": c(e3(x, sample_noise=False)["pred_vil"]), "T-E2": c(t2(x, sample_noise=False)["forecast"]), "T-E3": TE.mean(0)}
    f, ax = plt.subplots(3, 7, figsize=(FULL, 3.22)); f.subplots_adjust(wspace=.04, hspace=.2)
    for r, k in enumerate((2, 5, 11)):
        t = a[s + 12 + k]; show(ax[r, 0], t); ax[r, 0].set_ylabel(f"+{(k + 1) * 5} min", labelpad=2)
        for j, (n, p) in enumerate(P.items(), 1): h = show(ax[r, j], p[k], contour=t); ax[r, j].set_xlabel(f"CSI$_{{74}}$ {S.csi(p[k], t):.2f}", fontsize=7, labelpad=1.5)
    for j, n in enumerate(["Observed"] + [NAME[m] for m in P]): ax[0, j].set_title(n, fontsize=7.5, pad=2)
    cb = f.colorbar(h, cax=f.add_axes([.908, .13, .008, .73])); cb.set_ticks([0, 74, 133, 254]); cb.outline.set_linewidth(.3); save(f, "fig_maps.pdf")
    # ensemble figure
    sp = LinearSegmentedColormap.from_list("s", ["#ffffff", "#c9b6e4", "#7a52b3", "#2a0f52"]); f = plt.figure(figsize=(COL, 1.42)); g = f.add_gridspec(1, 4, width_ratios=[1, 1, .42, 1.12], wspace=.07)
    for j, (E, n) in enumerate(((CE, "ConvLSTM-PL"), (TE, "EF-S-PL"))):
        y = f.add_subplot(g[0, j]); h = show(y, E.std(0, ddof=1)[11], sp, 60); y.set_title(("(a) " if j == 0 else "") + n, fontsize=7, pad=2)
    p = y.get_position(); cb = f.colorbar(h, cax=f.add_axes([p.x0 - p.width * 1.03, p.y0 - .09, p.width * 2.03, .035]), orientation="horizontal"); cb.set_ticks([0, 30, 60]); cb.ax.tick_params(labelsize=6, pad=1); cb.outline.set_linewidth(.3); cb.set_label("spread at +60 min (VIL)", fontsize=6.5, labelpad=0)
    y = f.add_subplot(g[0, 3]); t = d[d.split == "target_test"]
    for m in ("C-E3", "T-E3"):
        q = t[t.model == m].groupby("lead"); line(y, m, LEADS, np.sqrt(q["var"].mean() * 1.1 / q.mse_ens.mean()))
    y.axhline(1, color=INK, lw=.6, ls=":"); y.text(15, .97, "calibrated", fontsize=6, va="top"); y.set_ylim(0, 1.08); y.set_xticks(LEADS); y.set_title("(b) Spread / skill", loc="left", fontsize=7.5, pad=2); y.set_xlabel("Lead time (min)", labelpad=1, fontsize=7); grid(y); save(f, "fig_ensemble.pdf")


if __name__ == "__main__":
    TAG = "_smoke" if "smoke" in sys.argv else ""; want = [a for a in sys.argv[1:] if a != "smoke"]; d = load()
    for n, fn in dict(lead=lambda: lead(d), region=lambda: region(d), blur=lambda: blur(d), training=training, domain=domain, maps=lambda: maps(d)).items():
        if not want or n in want: fn()
