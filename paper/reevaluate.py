"""Re-run all six trained checkpoints on every source-validation and target-test window.

Writes paper/results/per_window.csv (one row per model, window, lead time) with raw
contingency counts, MAE/MSE, ensemble variance and CRPS, plus paper/results/psd.npz with
mean radially averaged power spectra. Events are looked up by ID, never by manifest h5_index.

Run:  python paper/reevaluate.py [max_events]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import h5py, numpy as np, pandas as pd, torch, yaml
import torch.nn.functional as F
from tqdm import tqdm
from src.utils.config import load_checkpoint
from earthformer.model import EarthformerProbabilistic

OUT = ROOT / "paper/results"; DEV = torch.device("cuda")
LEADS, TH, K = [2, 5, 8, 11], [16, 74, 133, 160], 10
CAT = pd.read_csv(ROOT / "data/raw/CATALOG.csv", low_memory=False)
CAT = CAT[CAT.img_type == "vil"].drop_duplicates("id").set_index("id")
FAST = h5py.File(ROOT / "data/processed/vil_fast_256.h5", "r")
POS = {x.decode(): i for i, x in enumerate(FAST["id"][:])}
RAW = {}


def event(eid):
    """(49,256,256) uint8 tensor; raw events are resized exactly as create_fast_dataset.py does."""
    if eid in POS:
        return torch.from_numpy(FAST["vil"][POS[eid]]).permute(2, 0, 1).to(DEV)
    c = CAT.loc[eid]; f = c.file_name.split("/")[-1]
    h = RAW.setdefault(f, h5py.File(ROOT / "data/raw/vil" / f, "r"))
    assert h["id"][int(c.file_index)].decode() == eid
    ev = torch.from_numpy(h["vil"][int(c.file_index)]).permute(2, 0, 1)[:, None].float().to(DEV)
    ok = (ev < 254.5).float()
    v = F.interpolate(ev * ok, size=(256, 256), mode="bilinear", align_corners=False).round()
    k = F.interpolate(ok, size=(256, 256), mode="nearest")
    return torch.where(k > .5, v, torch.full_like(v, 255.)).clamp(0, 255).to(torch.uint8)[:, 0]


def conv(n): return load_checkpoint(ROOT / f"outputs/checkpoints/{n}/best_checkpoint.pt", device=DEV)[0].eval()


def earth(folder, pat, cvae):
    c = yaml.safe_load(open(ROOT / "earthformer/config.yaml", encoding="utf-8"))["model"]
    m = EarthformerProbabilistic(base_dim=c["base_dim"], latent_dim=c["latent_dim"], cuboid_size=tuple(c["cuboid_size"]),
        enc_depth=c["enc_depth"], dec_depth=c["dec_depth"], use_pattern_branch=pat, use_latent_cvae=cvae).to(DEV)
    ck = torch.load(ROOT / f"outputs/checkpoints/{folder}/best_model.pt", map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model_state_dict"]); return m.eval()


yy, xx = torch.meshgrid(torch.fft.fftfreq(256) * 256, torch.fft.fftfreq(256) * 256, indexing="ij")
RB = torch.sqrt(yy ** 2 + xx ** 2).round().long().to(DEV).flatten(); RN = torch.bincount(RB).float()


def psd(x):
    """Radially averaged power spectrum of (..., 256, 256), summed over leading dims except lead time (dim 1)."""
    p = torch.fft.fft2(x.float()).abs() ** 2; p = p.sum(0).flatten(1)
    return torch.stack([torch.bincount(RB, weights=q) / RN for q in p]).cpu().numpy()


def score(rows, name, p, y, ok, meta, ens=None):
    """p,y,ok: (B,4,256,256). ens: (K,B,4,256,256) or None. p is the field that is scored."""
    n = ok.sum((-1, -2)).clamp(min=1); e = (p - y) * ok
    r = {"n_valid": ok.sum((-1, -2)), "mae": e.abs().sum((-1, -2)) / n, "mse": (e ** 2).sum((-1, -2)) / n}
    for t in TH:
        a, b = (p >= t / 254) & (ok > 0), (y >= t / 254) & (ok > 0)
        r[f"h{t}"], r[f"m{t}"], r[f"f{t}"] = ((a & b).sum((-1, -2)), (~a & b).sum((-1, -2)), (a & ~b).sum((-1, -2)))
    if ens is not None:
        r["var"] = (ens.var(0, unbiased=True) * ok).sum((-1, -2)) / n
        s = ens.sort(0).values; w = (2 * torch.arange(1, K + 1, device=DEV) - K - 1).float().view(-1, 1, 1, 1, 1)
        crps = (ens - y).abs().mean(0) - (w * s).sum(0) / K ** 2      # = E|X-y| - 0.5 E|X-X'|
        r["crps"] = (crps * ok).sum((-1, -2)) / n
        em = (ens.mean(0) - y) * ok; r["mse_ens"] = (em ** 2).sum((-1, -2)) / n; r["mae_ens"] = em.abs().sum((-1, -2)) / n
        for t in TH:
            a, b = (ens.mean(0) >= t / 254) & (ok > 0), (y >= t / 254) & (ok > 0)
            r[f"eh{t}"], r[f"em{t}"], r[f"ef{t}"] = ((a & b).sum((-1, -2)), (~a & b).sum((-1, -2)), (a & ~b).sum((-1, -2)))
    r = {k: v.double().cpu().numpy() for k, v in r.items()}
    for i, (split, reg, eid, s) in enumerate(meta):
        for j, l in enumerate(LEADS):
            rows.append({"model": name, "split": split, "region": reg, "event_id": eid, "start": s, "lead": (l + 1) * 5, **{k: v[i, j] for k, v in r.items()}})


@torch.no_grad()
def main():
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    C = {"C-E1": conv("E1_baseline"), "C-E2": conv("E2_pattern_aware"), "C-E3": conv("E3_probabilistic")}
    E = {"T-E1": earth("earthformer_e1_baseline", False, False), "T-E2": earth("earthformer_e2_pattern_aware", True, False), "T-E3": earth("earthformer_e3_probabilistic", True, True)}
    for k, m in {**C, **E}.items(): print(k, sum(p.numel() for p in m.parameters()))
    torch.manual_seed(42); rows = []; P = {}
    for split in ("target_test", "source_val"):
        for _, ev in tqdm(list(pd.read_csv(ROOT / f"manifests/{split}.csv").iloc[:lim].iterrows()), desc=split, mininterval=30):
            a = event(ev.event_id); good = (a != 255); v = torch.where(good, a, 0).float() / 254
            S = [0, 12, 24]; x = torch.stack([v[s:s + 12] for s in S])[:, :, None]
            idx = [[s + 12 + l for l in LEADS] for s in S]; y, ok = v[torch.tensor(idx)], good[torch.tensor(idx)].float()
            meta = [(split, ev.region, ev.event_id, s) for s in S]; pr = {"E0": x[:, -1:, 0].expand(-1, 4, -1, -1)}; ens = {}
            for k, m in C.items(): pr[k] = (m(x, sample_noise=False) if k == "C-E3" else m(x))["pred_vil"][:, LEADS, 0]
            for k, m in E.items(): pr[k] = m(x, sample_noise=False)["forecast"][:, LEADS, 0]
            ens["C-E3"] = torch.stack([C["C-E3"](x, sample_noise=True)["pred_vil"][:, LEADS, 0] for _ in range(K)])
            ens["T-E3"] = torch.stack([E["T-E3"](x, sample_noise=True)["forecast"][:, LEADS, 0] for _ in range(K)])
            for k, p in pr.items(): score(rows, k, p, y, ok, meta, ens.get(k))
            if split == "target_test":
                for k, p in {**pr, "truth": y, "T-E3 member": ens["T-E3"][0], "T-E3 mean": ens["T-E3"].mean(0)}.items(): P[k] = P.get(k, 0) + psd(p * ok)
    tag = "_smoke" if lim else ""
    pd.DataFrame(rows).to_csv(OUT / f"per_window{tag}.csv", index=False); np.savez(OUT / f"psd{tag}.npz", **P)


main()
