"""Mechanism probes on 60 random target storms: (1) raw forecast-head output of the collapsed EF-S, (2) latent usage in both PL models."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT)]
import numpy as np, torch, slides.make_figures as S
ids = S.MAN["target_test"].event_id.sample(60, random_state=3); t1 = S.earth("earthformer_e1_baseline", False, False); t3 = S.earth("earthformer_e3_probabilistic", True, True); c3 = S.conv("E3_probabilistic")
raw = []; t1.forecast_head.register_forward_hook(lambda m, i, o: raw.append((o.max().item(), (o < 0).float().mean().item()))); A = {k: [] for k in "cs cm ts tm cw_h cw_z".split()}
w = c3.forecast_decoder.block1[0].weight; print("decoder input weight norm per channel: hidden %.3f latent %.3f" % (w[:64].flatten(1).norm(dim=1).mean(), w[64:].flatten(1).norm(dim=1).mean()))
d = {"noise": [], "mean->0": []}
with torch.no_grad():
    for e in ids:
        x = S.window(S.event(e), 12); t1(x); o = c3(x, sample_noise=False); n = c3(x, sample_noise=True); A["cs"].append((.5 * o["latent_logvar"]).exp().mean().item()); A["cm"].append(o["latent_mu"].std().item())
        q = t3(x, sample_noise=False); A["ts"].append((.5 * q["prior_logvar"]).exp().mean().item()); A["tm"].append(q["prior_mu"].std().item()); d["noise"].append((n["pred_vil"] - o["pred_vil"]).abs().mean().item() * 254)
print("EF-S raw max", max(r[0] for r in raw), "min share<0", min(r[1] for r in raw)); print({k: np.mean(v).round(4) for k, v in A.items() if v}); print("mean |change| from sampling (VIL)", np.mean(d["noise"]))
