# %% [markdown]
# # Attacks 08 · Attacking a detector with no gradient: BPDA on the flow-physics features
#
# **The problem.** The flow-physics detector of the main project is a pipeline: optical flow (RAFT, a neural network), then a motion mask (a threshold), then 19 hand-made statistics in numpy (kurtosis, 3-sigma tails, a spectrum slope, SSIM after warping), then a linear probe.
# Thresholds and numpy have no gradient. Does that make the detector safe from the attacks of 01-07?
#
# **The paper.** A. Athalye, N. Carlini, D. Wagner, "Obfuscated Gradients Give a False Sense of Security", ICML 2018 ([arXiv 1802.00420](https://arxiv.org/abs/1802.00420)).
# Its answer: no. **BPDA** (backward pass differentiable approximation): run the real, non-differentiable pipeline forward, and on the way back use a differentiable stand-in that behaves about the same.
# Of 9 defences published at ICLR 2018, 7 relied on such obfuscated gradients; the paper circumvented 6 of them completely and 1 partially.
#
# **Our stand-in.** The flow is RAFT itself (differentiable). The motion mask is frozen at the clean clip's mask. Twelve of the 19 statistics are rewritten in torch, with the 3-sigma counts softened into sigmoids; the other seven (among them SSIM after warping) are held at their clean values in the backward pass.
# The forward pass, and every score reported, uses the **true** numpy pipeline.
#
# | section | question |
# |---|---|
# | 0 | Data and the physics probe (as attacks 07) |
# | 1 | The stand-in: does it reproduce the true features on clean clips? |
# | 2 | PGD with BPDA at 4 to 32 grey levels; scored by the true pipeline |
# | 3 | Controls: random noise; and the V-JEPA probe on the same attacked clips (transfer the other way) |
# | 4 | Lessons |
#
# **Data rules.** Physics-IQ objects on a table, no people.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_CLIPS = 2 if QUICK else 12
EPS = [8, 32] if QUICK else [4, 8, 16, 32]   # grey levels of 255
STEPS = 8 if QUICK else 15
FLOW_UPDATES_GRAD = 6                         # RAFT refinement steps in the backward stand-in (the true pipeline uses 12)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import config as C, data, embed as E, features as FT, flow as FL, masks as MK, physics as P, viz
from pvd import jepa_surprise as J
C.seed_everything()
OUT = C.OUTPUTS / "attacks08"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data and probe
#
# The 12 SVD-XT fakes of notebook 06 and their real twins; the physics probe and the V-JEPA probe are trained on the manifest without those scenes (as in attacks 07).
# The table lists the probe's weights on the standardised features: the attack has to move the heavy ones.

# %%
man = data.load_manifest(quick=False)
fake = man[man.source == "self_generated"].reset_index(drop=True)
held = set(fake.group)
real = man[(man.source == "physics_iq") & man.group.isin(held) & (man.perspective == "center")].reset_index(drop=True)
train = man[(man.source != "self_generated") & ~man.group.isin(held)].reset_index(drop=True)
y_tr = (train.label == "fake").astype(int).values
phys = FT.feature_table(pd.concat([train, real, fake], ignore_index=True), FT.COMMON, "raft", use_mask=True).set_index("clip_id")
probe_ph = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(
    phys.loc[train.clip_id, FT.PHYSICS_FEATURES].to_numpy(float), y_tr)
VJ = {r["clip_id"]: E.vjepa_pool(pd.Series(r)) for r in pd.concat([train, real, fake]).to_dict("records")}
probe_vj = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(np.stack([VJ[c] for c in train.clip_id]), y_tr)

test = pd.concat([real, fake], ignore_index=True)
test["P(fake) physics"] = probe_ph.predict_proba(phys.loc[test.clip_id, FT.PHYSICS_FEATURES].to_numpy(float))[:, 1]
test["P(fake) V-JEPA"] = probe_vj.predict_proba(np.stack([VJ[c] for c in test.clip_id]))[:, 1]
THR = {k: float(np.quantile(test[test.label == "real"][k], 0.9)) for k in ["P(fake) physics", "P(fake) V-JEPA"]}
coef = pd.Series(probe_ph[-1].coef_[0], FT.PHYSICS_FEATURES).sort_values(key=abs, ascending=False)
display(coef.round(3).rename("weight (standardised)").to_frame().T)
print("thresholds (90th percentile of held-out real takes):", {k: round(v, 3) for k, v in THR.items()})

# %% [markdown]
# ## 1 · The stand-in
#
# The differentiable path: frames → resize to 256 px (bilinear, anti-aliased) → RAFT (6 refinement steps) → the clean clip's mask → 12 statistics in torch → the same standardisation and probe.
# Soft 3-sigma tails: 1[|x − μ| > 3σ] becomes sigmoid((|x − μ| − 3σ) / (0.1 σ)). Features not rewritten keep their clean value.
# First check: on the clean clips, how close are the stand-in's features and score to the true ones?

# %%
REWRITTEN = ["flow_mag_s", "acc_cv", "div_tail3", "vort_tail3", "spec_slope", "vort_kurt", "div_kurt", "up_cos", "jump_rel",
             "vacc_med", "accel_rel", "up_frac"]
raft_model, _ = FL._raft(DEV)
for p in raft_model.parameters():
    p.requires_grad_(False)
imp, sc, lr = probe_ph[0], probe_ph[1], probe_ph[2]
W_ph = torch.tensor(lr.coef_[0] / sc.scale_, dtype=torch.float32, device=DEV)
B_ph = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())


def true_features(x):
    """The real pipeline on (T,3,H,W) frames in [0,1]: uint8, cv2 resize, RAFT (12 steps), mask, numpy statistics."""
    fr = FL.resize_short((x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8), FT.COMMON.short)
    fl = FL.raft(fr)
    mask = MK.motion_mask(fl, fr)
    f = P.clip_features(fr, fl, mask, fps=FT.COMMON.fps)
    f["flow_mag_s"] = f["flow_mag"] * FT.COMMON.fps
    return f, mask, fr.shape[1:3]


def true_score(f):
    return float(probe_ph.predict_proba(np.array([[f[c] for c in FT.PHYSICS_FEATURES]], float))[0, 1])


def t_grad(a, axis):
    return torch.gradient(a, dim=axis)[0]


def soft_tail(x):
    mu, s = x.mean(), x.std() + 1e-6
    return torch.sigmoid(((x - mu).abs() - 3 * s) / (0.1 * s)).mean()


def kurt(x):
    z = (x - x.mean()) / (x.std(unbiased=False) + 1e-6)
    return (z ** 4).mean() - 3


def spec_slope_t(flow, k_lo=4):
    T, H, W, _ = flow.shape
    f = flow - flow.reshape(T, -1, 2).mean(1)[:, None, None, :]
    win = torch.outer(torch.hann_window(H, periodic=False, device=flow.device), torch.hann_window(W, periodic=False, device=flow.device))
    f = f * win[None, :, :, None] / torch.sqrt((win ** 2).mean())
    U, V = torch.fft.fft2(f[..., 0]) / (H * W), torch.fft.fft2(f[..., 1]) / (H * W)
    e2d = (0.5 * (U.abs() ** 2 + V.abs() ** 2)).mean(0)
    ky = torch.fft.fftfreq(H, device=flow.device) * min(H, W); kx = torch.fft.fftfreq(W, device=flow.device) * min(H, W)
    kb = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long().flatten()
    kmax = min(H, W) // 2
    E_ = torch.zeros(kb.max() + 1, device=flow.device).index_add_(0, kb, e2d.flatten())[1:kmax + 1]
    k = torch.arange(1, kmax + 1, device=flow.device, dtype=torch.float32)
    m = (k >= k_lo) & (k <= kmax / 4)
    lx, ly = torch.log(k[m]), torch.log(E_[m] + 1e-20)
    return ((lx - lx.mean()) * (ly - ly.mean())).sum() / ((lx - lx.mean()) ** 2).sum()


def stand_in_features(x, mask_np, size, f_clean):
    """Differentiable approximation of the probe's input. x (T,3,H,W) in [0,1]."""
    h, w = size
    xs = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False) * 2 - 1     # RAFT expects [-1, 1]
    flows = []
    for t in range(len(xs) - 1):
        flows.append(raft_model(xs[t:t + 1], xs[t + 1:t + 2], num_flow_updates=FLOW_UPDATES_GRAD)[-1][0].permute(1, 2, 0))
    flow = torch.stack(flows)                                          # T-1,H,W,2
    m = torch.from_numpy(mask_np).to(DEV)
    fps = FT.COMMON.fps
    mag = flow.norm(dim=-1)
    u, v_up = flow[..., 0], -flow[..., 1]
    vort = t_grad(v_up, 2) + t_grad(u, 1)                              # dv/dx - du/dy with d/dy = -d/drow
    div = t_grad(flow[..., 0], 2) + t_grad(flow[..., 1], 1)
    keep = [t for t in range(len(flow)) if bool(m[t].any())]           # as pvd.physics: frames with an empty mask are dropped
    if len(keep) < 3:
        raise ValueError(f"only {len(keep)} frames with a non-empty motion mask")
    vt = torch.stack([flow[t][m[t]].mean(0) for t in keep])            # (frames kept), 2
    a = vt[1:] - vt[:-1]; am = a.norm(dim=1)
    d = (flow[1:] - flow[:-1]).norm(dim=-1); mm = m[1:] & m[:-1]
    mean = vt.mean(0)
    uu, vv = flow[..., 0][m], flow[..., 1][m]; mg = torch.sqrt(uu ** 2 + vv ** 2 + 1e-12)
    out = dict(f_clean)
    out.update({"flow_mag_s": mag[m].mean() * fps, "acc_cv": am.std(unbiased=False) / (am.mean() + 1e-9),
                "div_tail3": soft_tail(div[m]), "vort_tail3": soft_tail(vort[m]), "spec_slope": spec_slope_t(flow),
                "vort_kurt": kurt(vort[m]), "div_kurt": kurt(div[m]), "up_cos": -mean[1] / (mean.norm() + 1e-8),
                "jump_rel": am.max() / (vt.norm(dim=1).median() + 1e-6), "vacc_med": a[:, 1].median(),
                "accel_rel": d[mm].mean() / (mag[m].mean() + 1e-8), "up_frac": (mg * torch.sigmoid(-vv / 0.05)).sum() / (mg.sum() + 1e-8)})
    return out


def stand_in_logit(feats):
    v = torch.stack([feats[c] if torch.is_tensor(feats[c]) else torch.tensor(float(feats[c]), device=DEV) for c in FT.PHYSICS_FEATURES])
    v = torch.where(torch.isfinite(v), v, torch.tensor(imp.statistics_, dtype=torch.float32, device=DEV))
    return (v.float() * W_ph).sum() + B_ph


clips = fake.head(N_CLIPS)
X0 = {r.clip_id: torch.from_numpy(J._view_frames(r, FT.COMMON)[:FT.COMMON.frames]).permute(0, 3, 1, 2).float().div(255).to(DEV)
      for r in clips.itertuples()}
clean, chk = {}, []
for k, x in X0.items():
    f, mask, size = true_features(x)
    clean[k] = (f, mask, size)
    with torch.no_grad():
        fs = stand_in_features(x, mask, size, f)
    chk.append({"clip": k, "P(fake) true": true_score(f), "P(fake) stand-in": torch.sigmoid(stand_in_logit(fs)).item(),
                "P(fake) cached": float(test.set_index("clip_id").loc[k, "P(fake) physics"])}
               | {f"{c}: true / stand-in": f"{f[c]:.3g} / {float(fs[c]):.3g}" for c in ["flow_mag_s", "acc_cv", "spec_slope", "vort_tail3"]})
chk = pd.DataFrame(chk)
display(chk.round(3))

# %% [markdown]
# ## 2 · PGD with BPDA
#
# Each step: the gradient of the stand-in's logit with respect to the frames (through RAFT), a signed step, projection to ±ε. Every 5 steps and at the end the clip is scored by the **true** pipeline; the version with the lowest true score is kept (the attacker can run the real detector forward, it just has no gradient).
# Physics measures motion, so larger budgets than in 01-07 are tried: up to 32 grey levels.

# %%
def bpda(k, eps, steps=STEPS):
    x0 = X0[k]; f0, mask, size = clean[k]
    e, a, x = eps / 255, 2.5 * eps / 255 / steps, x0.clone()
    best, best_s = x0, true_score(f0)
    for i in range(steps):
        x.requires_grad_(True)
        g, = torch.autograd.grad(stand_in_logit(stand_in_features(x, mask, size, f0)), x)
        assert torch.isfinite(g).all() and g.abs().sum() > 0, f"{k}: gradient not finite or all zero at step {i}"
        x = (x.detach() - a * g.sign()).clamp(x0 - e, x0 + e).clamp(0, 1)
        if (i + 1) % 5 == 0 or i == steps - 1:
            xr = (x * 255).round() / 255
            s = true_score(true_features(xr)[0])
            if s < best_s:
                best, best_s = xr, s
    return best, best_s


MEANV = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STDV = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
vj = J.load_model("vitg", DEV)


def vj_score(x):
    crop = vj.config.crop_size
    h, w = x.shape[-2:]; s = int(round(crop * 292 / 256)) / min(h, w)
    z = F.interpolate(x[:12], size=(int(round(h * s)), int(round(w * s))), mode="bilinear", antialias=True, align_corners=False)
    h, w = z.shape[-2:]; t0, l0 = (h - crop) // 2, (w - crop) // 2
    z = ((z[..., t0:t0 + crop, l0:l0 + crop] - MEANV) / STDV).half().unsqueeze(0)
    with torch.no_grad():
        e = vj.encoder(pixel_values_videos=z).last_hidden_state.float().mean(1)[0].cpu().numpy()
    return float(probe_vj.predict_proba(e[None])[0, 1])


rows, ADV = [], {}
gen = torch.Generator().manual_seed(0)
for k, x0 in X0.items():
    rows.append({"clip": k, "eps": 0, "input": "clean", "P(fake) physics (true)": true_score(clean[k][0]), "P(fake) V-JEPA": vj_score(x0)})
    for eps in EPS:
        adv, s = bpda(k, eps); ADV[(k, eps)] = adv
        rnd = ((x0 + (torch.randint(0, 2, x0.shape, generator=gen).to(DEV).float() * 2 - 1) * eps / 255).clamp(0, 1) * 255).round() / 255
        rows.append({"clip": k, "eps": eps, "input": "BPDA on physics", "P(fake) physics (true)": s, "P(fake) V-JEPA": vj_score(adv)})
        rows.append({"clip": k, "eps": eps, "input": "random ±eps", "P(fake) physics (true)": true_score(true_features(rnd)[0]), "P(fake) V-JEPA": vj_score(rnd)})
res = pd.DataFrame(rows)
res["physics flags"] = res["P(fake) physics (true)"] > THR["P(fake) physics"]
res["V-JEPA flags"] = res["P(fake) V-JEPA"] > THR["P(fake) V-JEPA"]
summ = res.groupby(["input", "eps"], sort=False).agg(clips=("clip", "size"), physics_median=("P(fake) physics (true)", "median"),
                                                     physics_flags=("physics flags", "mean"), vjepa_median=("P(fake) V-JEPA", "median"),
                                                     vjepa_flags=("V-JEPA flags", "mean")).reset_index()
display(summ.round(3))

# %% [markdown]
# **What it looks like.** The clip the detector is surest about when clean, at the smallest budget (ε = 4): a frame before and after the attack, the change (amplified to fill the colour scale), and the optical flow the physics detector measures, before and after.
# The pixel change is faint grain. The flow, which is what the detector reads, is what the attack moves: colour is the direction of motion, its strength the speed (white = still).

# %%
# the clip the detector is surest about when clean, at the smallest budget (the headline: ε = 4 is enough)
k0 = res[res["input"] == "clean"].set_index("clip")["P(fake) physics (true)"].idxmax(); e0 = min(EPS)
t0 = FT.COMMON.frames // 2
def flow_and_frames(x):
    fr = FL.resize_short((x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8), FT.COMMON.short)
    return fr, FL.raft(fr)
fr_c, fl_c = flow_and_frames(X0[k0]); fr_a, fl_a = flow_and_frames(ADV[(k0, e0)])
d = np.abs(fr_a[t0].astype(float) - fr_c[t0].astype(float)).mean(-1)
vmax = float(np.percentile(np.linalg.norm(np.concatenate([fl_c[t0], fl_a[t0]]), axis=-1), 99))   # one scale for both flow panels
df = np.linalg.norm(fl_a[t0] - fl_c[t0], axis=-1); dmax = float(np.percentile(df, 99))
sc = res[(res["clip"] == k0) & (res["input"].isin(["clean", "BPDA on physics"])) & (res["eps"].isin([0, e0]))]["P(fake) physics (true)"].tolist()
fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
axs[0, 0].imshow(fr_c[t0]); axs[0, 0].set_title(f"clean frame (P(fake) physics {sc[0]:.2f})")
axs[0, 1].imshow(fr_a[t0]); axs[0, 1].set_title(f"after BPDA, ±{e0}/255 (P(fake) physics {sc[1]:.2f})")
im = axs[0, 2].imshow(d, cmap="magma", vmin=0, vmax=e0); axs[0, 2].set_title(f"|change|, grey levels (0 to {e0})"); plt.colorbar(im, ax=axs[0, 2], fraction=0.04)
axs[1, 0].imshow(viz.flow_to_rgb(fl_c[t0], vmax)); axs[1, 0].set_title("RAFT flow, clean")
axs[1, 1].imshow(viz.flow_to_rgb(fl_a[t0], vmax)); axs[1, 1].set_title("RAFT flow, after BPDA")
im = axs[1, 2].imshow(df, cmap="magma", vmin=0, vmax=dmax); axs[1, 2].set_title("|flow change|, px per frame"); plt.colorbar(im, ax=axs[1, 2], fraction=0.04)
for a in axs.flat: a.axis("off")
plt.suptitle(f"{k0}: what BPDA changes in the pixels and in the motion", y=1.0); plt.tight_layout()
plt.savefig(OUT / "bpda_example.png", dpi=110); plt.show()

# %% [markdown]
# ## 3 · Controls
#
# Read in the table above:
# * **random ±ε**: if random noise lowers the physics score as much as BPDA, the gradient did nothing.
# * **V-JEPA on the BPDA clips**: the attack never looked at V-JEPA. If V-JEPA still flags them, two detectors of different kinds do what one cannot.
# * **stand-in check** (section 1): if the stand-in's score were far from the true one, the attack would be steering by a broken compass.

# %% [markdown]
# ## 4 · Lessons
#
# Full run 2026-11-22: 12 SVD fakes (held-out matched-fakes scenes), BPDA 15 steps at ε = 4, 8, 16, 32 grey levels. Twelve clips: a demonstration, not a rate. The cell below prints the numbers.
#
# 1. **A detector with no gradient can still be attacked.** The physics detector runs numpy statistics on RAFT flow, so no gradient reaches the pixels. A differentiable stand-in (RAFT with 6 updates, the clean motion mask frozen, the 12 statistics rewritten in torch with soft tails) is close enough: its P(fake) is within 0.2 of the true one on all 12 clips, and the attack keeps the version the *true* pipeline scores lowest.
# 2. **It works at 4 grey levels, on every clip.** Clean, the detector flags 9 of 12 fakes (median P(fake) 0.430, threshold 0.386). After BPDA at ε = 4 it flags 0 of 12 (median 0.120), and 0 of 12 at every larger budget (median 0.121, 0.105, 0.057 at ε = 8, 16, 32). Random noise of the same size flags 10 of 12 at ε = 4 and 11 of 12 at ε = 32. Caveat: the threshold is the 90th percentile of only 22 real takes from the test scenes, so it is itself uncertain.
# 3. **A bug hid two clips from the attack (found by review 2026-11-22, fixed and rerun the same day).** The first run left 2 of 12 flagged at every budget. For exactly those two clips (928553e269, 36288be7af) some frames have an empty motion mask; their mean motion was NaN, so the stand-in's `acc_cv` was NaN, and `torch.where` replaced the value but not its gradient, so the attack never moved them. The stand-in now drops empty-mask frames as `pvd.physics` does (`acc_cv` 1.02 and 1.03 against the true 0.968 and 1.04), and every BPDA step asserts a finite, non-zero gradient. Lesson: a NaN that is patched in the forward pass can still poison the backward pass silently.
# 4. **No transfer to V-JEPA; the opposite.** V-JEPA flags 12 of 12 after every attack, and its median P(fake) rises with the budget: 0.029 clean, 0.107 at ε = 4, 0.269 at ε = 8, 0.569 at ε = 16, 0.932 at ε = 32. With notebook 07: each attack fools the detector it is aimed at and does not fool the other. Only this attack, at ε ≥ 16, clearly makes clips look more fake to the other detector; notebook 07's ε = 2 attack did not (physics median 0.447 -> 0.411).
# 5. **So two different detectors are a real defence against a one-detector attacker,** and a joint attack (one change against both losses, as in notebook 06) is the obvious next test. It is not run here.

# %%
print({k: round(v, 3) for k, v in THR.items()})
print(chk.round(3).to_string(index=False))
print(summ.round(3).to_string(index=False))
