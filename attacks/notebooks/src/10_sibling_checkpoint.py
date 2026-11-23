# %% [markdown]
# # Attacks 10 · The winner's sibling: does a change made on one checkpoint fool the next?
#
# **The question.** The DFDC winner published seven checkpoints of the same EfficientNet-B7 (from five random seeds; seeds 777 and 888 have two each), and averaged them in the winning submission.
# Attacks 01 fooled one of them (seed 111) at one grey level. An attacker who has seed 111 and faces a platform running seed 555, or the average of both: do they need anything more?
# Attacks 02 asked the same question for Wang et al.'s ResNet-50 and found that a sibling checkpoint transfers almost everything (AUC 0.34 at one grey level), while a model trained by someone else transfers nothing.
#
# | section | question |
# |---|---|
# | 0 | Data and the two checkpoints |
# | 1 | Made on seed 111, tested on seed 555 and on their average |
# | 2 | Made on both at once (the average): the price of an ensemble of siblings |
# | 3 | Lessons |
#
# **Data rules.** FF++ face crops as in attacks 01 (Deepfakes c23 and their originals). No face is shown.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_VIDEOS = 6 if QUICK else 12          # FF++ Deepfakes c23 videos and their originals; 4 crops each
EPS = [0.5, 1, 2, 4]                   # grey levels of 255
STEPS = 10

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from pvd import config as C, dfdc as D, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks10"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data and the two checkpoints
#
# Seed 111 (`final_111_..._0_36`) and seed 555 (`final_555_..._0_19`) from the winner's GitHub release (MIT licence), both loaded with `weights_only=True`.
# The **average** is the mean of the two probabilities, the way the winning submission combined its checkpoints.
#
# | column | meaning |
# |---|---|
# | goal | fake -> real (hide a fake) or real -> fake (frame a real video) |
# | made on | the model(s) whose gradient computed the change |
# | eps | budget in grey levels |
# | flipped: X | share of the attacked crops whose label X now gets wrong (threshold 0.5) |

# %%
nets = {s: D.load_winner(DEV, seed=s) for s in ["111", "555"]}
for m in nets.values():
    for p in m.parameters():
        p.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def logit(s, x):
    return nets[s]((x - MEAN) / STD)[:, 0]


def probs(x, batch=4):
    with torch.no_grad():
        out = {s: torch.cat([torch.sigmoid(logit(s, x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy() for s in nets}
    out["average"] = (out["111"] + out["555"]) / 2
    return out


ff = D.ffpp_rows("c23", N_VIDEOS)
ff = ff[ff.method.isin(["original", "Deepfakes"])]
crops, labels = [], []
for r in ff.itertuples():
    c = D.cached_faces(r.name, r.path, n_frames=16)["crops"][::4][:4]
    crops.append(c); labels += [r.label] * len(c)
X = torch.from_numpy(np.concatenate(crops)).permute(0, 3, 1, 2).float().div(255).to(DEV)
y = np.array(labels)
P0 = probs(X)
right = {k: (v > 0.5) == (y == 1) for k, v in P0.items()}
ok = right["111"] & right["555"]
print(f"{len(X)} crops ({(y == 1).sum()} fake, {(y == 0).sum()} real)")
print({k: f"{v.mean():.3f}" for k, v in right.items()}, "accuracy on clean crops")
print(f"correlation of the two seeds' P(fake): {np.corrcoef(P0['111'], P0['555'])[0, 1]:.3f}; both right on {ok.sum()} crops "
      f"({(ok & (y == 1)).sum()} fakes, {(ok & (y == 0)).sum()} reals): these are attacked")

# %% [markdown]
# **The two checkpoints, side by side.** Each dot is one clean crop (no face shown): its P(fake) from seed 111 against seed 555.
# Siblings trained from the same recipe agree closely; the attack question is whether a change made on one moves the other the same way.

# %%
fig, ax = plt.subplots(figsize=(5.2, 5))
for lab, c, name in [(1, "tab:red", "fake"), (0, "tab:blue", "real")]:
    ax.scatter(P0["111"][y == lab], P0["555"][y == lab], s=18, c=c, alpha=0.7, label=name)
ax.axvline(0.5, ls=":", c="gray"); ax.axhline(0.5, ls=":", c="gray"); ax.plot([0, 1], [0, 1], c="gray", lw=0.6)
ax.set_xlabel("P(fake), seed 111"); ax.set_ylabel("P(fake), seed 555"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
ax.set_title(f"Clean crops: the two seeds agree (r = {np.corrcoef(P0['111'], P0['555'])[0, 1]:.2f})")
plt.tight_layout(); plt.savefig(OUT / "seeds_scatter.png", dpi=110); plt.show()

# %% [markdown]
# ## 1 and 2 · Made on one seed, on the other, and on both
#
# PGD, 10 steps, rounded to whole grey levels. "made on both" lowers (or raises) the sum of the two logits, the simplest attack on an average.
# Control: random ±ε noise.

# %%
viz.pipeline_diagram([("face crop", "both seeds right"), ("seed 111", "the attacker's\ncopy"), ("PGD", "|change| <= eps"),
                      ("seed 555", "never touched"), ("average", "what the winner\nsubmitted")], title="Transfer to a sibling checkpoint", width=2.4)
plt.savefig(OUT / "design.png", dpi=120, bbox_inches="tight"); plt.show()


def pgd(models, x0, eps, direction, steps=STEPS, batch=4):
    e, a = eps / 255, 2.5 * eps / 255 / steps
    out = []
    for i in range(0, len(x0), batch):
        xb0 = x0[i:i + batch]; x = xb0.clone()
        for _ in range(steps):
            x.requires_grad_(True)
            g, = torch.autograd.grad(sum(logit(s, x).sum() for s in models), x)
            x = (x.detach() + direction * a * g.sign()).clamp(xb0 - e, xb0 + e).clamp(0, 1)
        out.append(x.detach())
    return (torch.cat(out) * 255).round() / 255


gen = torch.Generator(device="cpu").manual_seed(0)
rows = []
for direction, cls, goal in [(-1, 1, "fake -> real"), (+1, 0, "real -> fake")]:
    idx = np.flatnonzero(ok & (y == cls))
    x0 = X[idx]
    for eps in EPS:
        noise = ((torch.randint(0, 2, x0.shape, generator=gen).float() * 2 - 1) * eps / 255).to(DEV)
        for made_on, xa in [("seed 111", pgd(["111"], x0, eps, direction)), ("seed 555", pgd(["555"], x0, eps, direction)),
                            ("both (sum of logits)", pgd(["111", "555"], x0, eps, direction)),
                            ("random ±eps", ((x0 + noise).clamp(0, 1) * 255).round() / 255)]:
            P = probs(xa)
            rows.append({"goal": goal, "eps": eps, "made on": made_on, "crops": len(idx),
                         **{f"flipped: {k}": float(((P[k] > 0.5) != (cls == 1)).mean()) for k in ["111", "555", "average"]}})
res = pd.DataFrame(rows)
display(res.round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, (goal, d) in zip(ax, res.groupby("goal", sort=False)):
    for made_on, ls in [("seed 111", "-"), ("both (sum of logits)", "--")]:
        dd = d[d["made on"] == made_on]
        for k, c in [("111", "C0"), ("555", "C1"), ("average", "C2")]:
            a.plot(dd.eps, dd[f"flipped: {k}"], ls, c=c, marker="o", label=f"made on {made_on}; judged by {k}")
    a.set(title=goal, xlabel="eps (grey levels)", xscale="log"); a.set_xticks(EPS, [str(e) for e in EPS])
ax[0].set_ylabel("share flipped"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "transfer.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · Lessons
#
# Full run 2026-11-22 (19 min on MPS): 96 FF++ crops from 12 Deepfakes videos and their originals; 70 that both seeds classify correctly were attacked (31 fakes, 39 reals). One run. The cell below prints the numbers.
#
# 1. **The siblings agree but are not copies.** Clean accuracy 0.792 (seed 111) and 0.771 (seed 555), correlation of their scores 0.869.
# 2. **A change made on seed 111 mostly fools seed 555.** At one grey level: 77% of fakes hidden from seed 555 (100% from seed 111 itself), 69% of reals framed. Random ±1 noise: 0% and 3%. As with Wang's twin checkpoint in attacks 02, the sibling shares most of the weakness.
# 3. **Averaging the two checkpoints is no defence.** The single-seed change made on 111 already fools the average on 90% of fakes and 92% of reals at ε = 1. A change made on both reaches 100% / 100% at ε = 1. Caveat: this average contains the attacker's own checkpoint at weight 1/2. The pure sibling transfer is 77% of 31 fakes; against an average of seven siblings the attacker's copy would weigh 1/7, and that was not tested.
# 4. **Transfer is not monotone in ε at this size:** 111 -> 555 hides 90% of fakes at ε = 2 and 84% at ε = 4 (31 crops: one crop is 3.2 points). With step size tied to ε and 10 steps, a larger budget overshoots into directions specific to seed 111 (HYPOTHESIS, not tested).
# 5. **The ε = 0.5 rows are not a half-level attack:** after rounding to whole grey levels, each value moves by 0 or 1 level, so they measure a sparse one-level change. No lesson uses them.
# 6. **For a platform:** an ensemble only helps if its members fail differently. Seeds of one recipe do not; attacks 07 and 08 showed that different *kinds* of detector do.

# %%
print(res.round(3).to_string(index=False))
