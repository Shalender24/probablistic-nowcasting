"""Score our models and the released Earthformer (NeurIPS 2022) on storms neither side has seen.

Every model predicts the same 12 frames s+13..s+24. Earthformer reads s..s+12 (13 frames, 384x384, /255);
ours read s+1..s+12 (12 frames, 256x256, /254). Scoring is in VIL units on a 256 grid and on a 384 grid.

Run:  python comparison/compare.py [max_events]     then  python comparison/summarize.py
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import h5py, numpy as np, pandas as pd, torch, yaml
import torch.nn.functional as F
from tqdm import tqdm
from src.utils.config import load_checkpoint
from earthformer.model import EarthformerProbabilistic
from comparison.earthformer_official.cuboid_transformer.cuboid_transformer import CuboidTransformerModel

OUT = ROOT / "comparison/results"; DEV = torch.device("cuda")
TH, K, STARTS = [16, 74, 133, 160, 181, 219], 10, [0, 12, 24]


def storms():
    """Target storms after Earthformer's training and validation periods, without overlap with our source storms."""
    c = pd.read_csv(ROOT / "data/raw/CATALOG.csv", low_memory=False)
    c = c[c.img_type == "vil"].drop_duplicates("id").set_index("id")[["time_utc", "pct_missing", "file_name", "file_index"]]
    o = pd.read_csv(ROOT / "paper/results/test_overlap.csv").set_index("event_id")[["ov_train", "ov_val"]]
    m = pd.read_csv(ROOT / "manifests/target_test.csv").set_index("event_id")[["region"]].join(c).join(o)
    m["t"] = pd.to_datetime(m.time_utc)
    m = m[(m.t > "2019-06-01") & ~m.ov_train.astype(bool) & ~m.ov_val.astype(bool)].copy()
    m["clean"] = m.pct_missing == 0
    src = set(pd.concat([pd.read_csv(ROOT / f"manifests/source_{s}.csv").event_id for s in ("train", "val")]))
    assert not src & set(m.index) and m.t.min() > pd.Timestamp("2019-06-01") and m.index.is_unique
    return m


def event(r):
    """Raw (49,384,384) VIL and validity mask."""
    with h5py.File(ROOT / "data/raw/vil" / r.file_name.split("/")[-1], "r") as h:
        assert h["id"][int(r.file_index)].decode() == r.Index
        a = torch.from_numpy(h["vil"][int(r.file_index)]).permute(2, 0, 1).to(DEV)
    ok = a != 255
    return torch.where(ok, a, 0).float(), ok.float()


def resize(x, n): return F.interpolate(x.flatten(0, 1)[:, None], size=(n, n), mode="bilinear", align_corners=False)[:, 0].view(*x.shape[:2], n, n)


def ours_conv(n): return load_checkpoint(ROOT / f"outputs/checkpoints/{n}/best_checkpoint.pt", device=DEV)[0].eval()


def ours_ef(folder, pat, cvae):
    c = yaml.safe_load(open(ROOT / "earthformer/config.yaml", encoding="utf-8"))["model"]
    m = EarthformerProbabilistic(base_dim=c["base_dim"], latent_dim=c["latent_dim"], cuboid_size=tuple(c["cuboid_size"]),
        enc_depth=c["enc_depth"], dec_depth=c["dec_depth"], use_pattern_branch=pat, use_latent_cvae=cvae).to(DEV)
    ck = torch.load(ROOT / f"outputs/checkpoints/{folder}/best_model.pt", map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model_state_dict"]); return m.eval()


def official():
    c = yaml.safe_load(open(ROOT / "comparison/earthformer_official/earthformer_sevir_v1.yaml", encoding="utf-8"))["model"]
    n = len(c["enc_depth"])
    for a, b in (("self_pattern", "enc_attn_patterns"), ("cross_self_pattern", "dec_self_attn_patterns"), ("cross_pattern", "dec_cross_attn_patterns")):
        c[b] = [c.pop(a)] * n
    m = CuboidTransformerModel(**c)
    m.load_state_dict(torch.load(ROOT / "outputs/checkpoints/earthformer_official/earthformer_sevir.pt", map_location="cpu", weights_only=True), strict=True)
    return m.to(DEV).eval()


def score(rows, name, grid, p, y, ok, meta):
    """p, y, ok: (B,12,H,W) in VIL units."""
    n = ok.sum((-1, -2)).clamp(min=1); e = (p - y) * ok / 255
    r = {"n_valid": ok.sum((-1, -2)), "mae": e.abs().sum((-1, -2)) / n, "mse": (e ** 2).sum((-1, -2)) / n}
    for t in TH:
        a, b = (p >= t) & (ok > 0), (y >= t) & (ok > 0)
        r[f"h{t}"], r[f"m{t}"], r[f"f{t}"] = (a & b).sum((-1, -2)), (~a & b).sum((-1, -2)), (a & ~b).sum((-1, -2))
    r = {k: v.double().cpu().numpy() for k, v in r.items()}
    for i, mt in enumerate(meta):
        for l in range(12): rows.append({"model": name, "grid": grid, **mt, "lead": 5 * (l + 1), **{k: v[i, l] for k, v in r.items()}})


@torch.no_grad()
def main():
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    S = storms(); print(len(S), "storms,", S.clean.sum(), "clean"); S.to_csv(OUT / "storms.csv")
    if lim: S = S[S.clean].iloc[:lim]
    cm = {"ConvLSTM": ours_conv("E1_baseline"), "ConvLSTM-P": ours_conv("E2_pattern_aware"), "ConvLSTM-PL": ours_conv("E3_probabilistic")}
    em = {"EF-S": ours_ef("earthformer_e1_baseline", False, False), "EF-S-P": ours_ef("earthformer_e2_pattern_aware", True, False), "EF-S-PL": ours_ef("earthformer_e3_probabilistic", True, True)}
    off = official(); nets = {**cm, **em, "Earthformer": off}
    run = {"ConvLSTM": lambda x: cm["ConvLSTM"](x)["pred_vil"], "ConvLSTM-P": lambda x: cm["ConvLSTM-P"](x)["pred_vil"],
           "ConvLSTM-PL": lambda x: cm["ConvLSTM-PL"](x, sample_noise=False)["pred_vil"],
           "EF-S": lambda x: em["EF-S"](x, sample_noise=False)["forecast"], "EF-S-P": lambda x: em["EF-S-P"](x, sample_noise=False)["forecast"],
           "EF-S-PL": lambda x: torch.stack([em["EF-S-PL"](x, sample_noise=True)["forecast"] for _ in range(K)]).mean(0)}
    # inference time: one window, median of 10 after warm-up (EF-S-PL: one member)
    tm = {}
    for k in nets:
        f = (lambda: off(torch.rand(1, 13, 384, 384, 1, device=DEV))) if k == "Earthformer" else (lambda: em[k](torch.rand(1, 12, 1, 256, 256, device=DEV), sample_noise=True)) if k == "EF-S-PL" else (lambda: run[k](torch.rand(1, 12, 1, 256, 256, device=DEV)))
        ts = []
        for _ in range(13): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        tm[k] = 1000 * np.median(ts[3:])
    info = pd.DataFrame({"params_M": {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in nets.items()}, "ms_per_window": tm}); print(info)
    info.to_csv(OUT / "models.csv")
    torch.manual_seed(42); rows = []; maps = {}; keep = set(S[S.clean].index[:: max(1, S.clean.sum() // 4)][:4])
    for r in tqdm(list(S.itertuples()), mininterval=20):
        v, ok = event(r); v2 = resize(v[None], 256)[0].round(); ok2 = F.interpolate(ok[:, None], size=(256, 256), mode="nearest")[:, 0]; v2 = v2 * ok2
        tgt = torch.tensor([[s + 13 + l for l in range(12)] for s in STARTS])
        Y = {384: (v[tgt], ok[tgt]), 256: (v2[tgt], ok2[tgt])}
        x = torch.stack([v2[s + 1:s + 13] for s in STARTS])[:, :, None] / 254
        pred = {k: 254 * f(x)[:, :, 0].float() for k, f in run.items()}
        pred["Earthformer"] = 255 * torch.cat([off(v[s:s + 13][None, ..., None] / 255)[..., 0] for s in STARTS])
        both = {k: {g: p if p.shape[-1] == g else resize(p, g) for g in (256, 384)} for k, p in pred.items()}
        both["Persistence"] = {256: torch.stack([v2[s + 12] for s in STARTS])[:, None].expand(-1, 12, -1, -1), 384: torch.stack([v[s + 12] for s in STARTS])[:, None].expand(-1, 12, -1, -1)}
        meta = [{"event_id": r.Index, "region": r.region, "day": r.t.date(), "clean": r.clean, "start": s} for s in STARTS]
        for k, d in both.items():
            for g, p in d.items(): score(rows, k, g, p, *Y[g], meta)
        if r.Index in keep:
            maps[f"{r.Index}|input"] = v2[[12]].cpu().numpy(); maps[f"{r.Index}|truth"] = Y[256][0][0, [5, 11]].cpu().numpy()
            for k in both: maps[f"{r.Index}|{k}"] = both[k][256][0, [5, 11]].cpu().numpy()
    tag = "_smoke" if lim else ""
    pd.DataFrame(rows).to_csv(OUT / f"per_window{tag}.csv", index=False); np.savez_compressed(OUT / f"maps{tag}.npz", **maps)


if __name__ == "__main__": main()
