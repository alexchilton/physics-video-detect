# %% [markdown]
# # 03 · Combine and compare
#
# **The question.**
# Put the flow-physics features (01) and the surprise scores (02) together.
# How well do they separate real from generated clips *on a generator the model has never seen*?
# And do they beat a detector that only looks at image format?
#
# **Three honest rules in this notebook.**
# 1. **Grouped cross-validation.** Folds split by `group` (real web: YouTube video; real lab: Physics-IQ scene; fake: generator). Every test fold contains a generator absent from training, so this is leave-one-generator-out.
# 2. **Nuisance baseline.** The same models trained on sharpness, resolution and brightness only. Physics must beat that to mean anything.
# 3. **Zero-shot view.** A density fitted on real clips only scores everything. In practice we often have no fakes from the generator that matters.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
MODEL = "vitg"
N_BOOT = 300 if QUICK else 2000
N_SPLITS = 3

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Video, display
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audit as AU, config as C, data, features as FT, jepa_surprise as J, report as R, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "03"; OUT.mkdir(parents=True, exist_ok=True)
CFG = J.SurpriseCfg(MODEL, context=8, horizon=4, stride=2)       # same as CFG_COMMON in 02

# %%
viz.pipeline_diagram([("01 flow physics", "16 features"), ("02 surprise", "max, mean, distances,\ncontrol ratios"),
                      ("nuisance", "sharpness, resolution,\nbrightness"), ("grouped CV", "leave-one-generator-out"),
                      ("AUC + CI", "and per generator"), ("single-clip\nreport", "")], title="Notebook 03")
plt.show()

# %% [markdown]
# ### How the evaluation is split
#
# Each fold hides one generator completely. The score on that fold says how well the detector does on a generator it has never seen.

# %%
from IPython.display import Image
display(Image(filename=str(C.ROOT / "docs/diagrams/cv_folds.png")))

# %% [markdown]
# ## 1 · One table

# %%
df = data.load_manifest(quick=QUICK, n_quick=12)
flow = FT.feature_table(df, FT.COMMON, "raft", use_mask=True)
sur = J.surprise_for_manifest(df, CFG, FT.COMMON)
tab = AU.on_topic(flow.merge(sur.drop(columns=["cfg"]), on="clip_id"))
SETS = {
    "flow physics": FT.PHYSICS_FEATURES,
    "surprise": [c for c in sur.columns if c.startswith("jepa_")],
    "nuisance only": FT.NUISANCE_FEATURES,
}
SETS["physics + surprise"] = SETS["flow physics"] + SETS["surprise"]
SETS["everything"] = SETS["physics + surprise"] + SETS["nuisance only"]
y = (tab.label == "fake").astype(int).to_numpy()
groups = tab.group.to_numpy()            # CV folds: scenes (real) and generators (fake)
cig = ST.ci_groups(tab)                   # bootstrap: scenes (real) and single clips (fake)
print(tab.shape, "| groups:", tab.groupby("label").group.nunique().to_dict())
tab[["generator", "topic"] + SETS["surprise"][:3] + FT.PHYSICS_FEATURES[:3]].head()

# %% [markdown]
# ## 2 · Grouped cross-validation
#
# Out-of-fold (OOF) predictions: every clip is scored by a model that saw neither its scene nor its generator.
#
# **How to read the numbers.** There are only three generators. So there are two kinds of uncertainty:
# * **between generators**: the three per-generator AUCs (columns `cogvideo`, `modelscope_t2v`, `svd`). Their spread is the honest answer to "how well on a new generator?". Three numbers cannot give a 95% interval.
# * **within the generators we have**: the bracket, a bootstrap over real scenes and single fake clips.
#
# **Logistic regression is the primary model**, fixed before looking at results. Gradient boosting is shown as a second opinion; picking the better of the two per row would be choosing on the test folds.

# %%
def models():
    return {"logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
            "gboost": make_pipeline(SimpleImputer(strategy="median"),
                                    HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=C.SEED))}

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=C.SEED)
folds = list(cv.split(tab, y, groups))
for i, (tr, te) in enumerate(folds):
    te_tab = tab.iloc[te]
    print(f"fold {i}: test generators {sorted(set(te_tab[te_tab.label == 'fake'].generator))}, "
          f"test real groups {te_tab[te_tab.label == 'real'].group.nunique()}")

def oof(cols, model_name):
    X = tab[cols].to_numpy(float)
    p = np.full(len(tab), np.nan)
    for tr, te in folds:
        m = models()[model_name].fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p

res, OOF = [], {}
for set_name, cols in SETS.items():
    for mname in ["logreg", "gboost"]:
        p = oof(cols, mname)
        OOF[(set_name, mname)] = p
        a, lo, hi = ST.bootstrap_ci(ST.auc, y, p, cig, N_BOOT)
        res.append({"features": set_name, "model": mname, "n_feat": len(cols), "auc": a, "lo": lo, "hi": hi}
                   | ST.per_generator_auc(tab, p))
res = pd.DataFrame(res)
display(res.round(3))
res.to_csv(OUT / "cv_auc.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, m in enumerate(["logreg", "gboost"]):
    d = res[res.model == m]
    yy = np.arange(len(d)) + 0.18 * (i - 0.5)
    ax.errorbar(d.auc, yy, xerr=[d.auc - d.lo, d.hi - d.auc], fmt="o", label=m, capsize=3)
ax.set_yticks(np.arange(len(SETS)), list(SETS)); ax.axvline(0.5, color="k", ls=":")
ax.set_xlabel("OOF AUC, leave-one-generator-out (95% bootstrap CI within generators)"); ax.legend(); plt.tight_layout(); plt.show()
GENS = sorted(tab.loc[tab.label == "fake", "generator"].unique())
fig, ax = plt.subplots(figsize=(8, 3.5))
d = res[res.model == "logreg"].reset_index(drop=True)
for j, g in enumerate(GENS):
    ax.plot(d[g], np.arange(len(d)), "o", label=g, alpha=0.85)
ax.set_yticks(np.arange(len(d)), d.features); ax.axvline(0.5, color="k", ls=":")
ax.set(xlabel="AUC of each held-out generator (logreg)", title="Between-generator spread"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2b · Is the detector recognising the *real source* instead of the fake?
#
# Real clips come from four places: a physics lab (Physics-IQ, 180 clips), web video (Vript), dashcams (Nexar) and CCTV (UCF-Crime).
# Leave-one-generator-out hides the generator, but every real source is in training.
# A detector could learn "this looks like Physics-IQ, so real" and score well without knowing anything about fakes.
#
# **Simple example.** If all lab clips have a white background and the detector learns "white background = real", it will look excellent on lab clips and fail on a real clip shot outdoors.
#
# Two checks:
# 1. **Generator × source table**: the OOF AUC of each generator's fakes against each real source separately. If a detector only works against Physics-IQ, the Physics-IQ column carries it.
# 2. **Leave-one-source-and-generator-out**: train without one real source AND one generator, test on exactly those two. 4 sources × 3 generators = 12 folds. This is the honest version of "a new camera and a new generator".

# %%
SOURCES = ["physics_iq", "vript", "nexar", "ucf_crime"]
def matrix(p):
    return pd.DataFrame({s: {g: ST.auc(np.r_[np.zeros(((tab.source == s)).sum()), np.ones((tab.generator == g).sum())].astype(int),
                                       np.r_[p[(tab.source == s).to_numpy()], p[(tab.generator == g).to_numpy()]]) for g in GENS}
                         for s in SOURCES})
for k in ["flow physics", "surprise", "nuisance only"]:
    print(f"{k} (logreg OOF): AUC of generator (rows) vs real source (columns)")
    display(matrix(OOF[(k, "logreg")]).round(2))

def loso(cols):
    X = tab[cols].to_numpy(float); out = {}
    for s in SOURCES:
        for g in GENS:
            te = ((tab.source == s) | (tab.generator == g)).to_numpy()
            tr = ~te & ~((tab.label == "fake") & (tab.generator == g)).to_numpy()
            m = models()["logreg"].fit(X[tr], y[tr])
            out[(s, g)] = ST.auc(y[te], m.predict_proba(X[te])[:, 1])
    return pd.Series(out)
LOSO = pd.DataFrame({k: loso(SETS[k]) for k in SETS})
LOSO.index.names = ["held-out real source", "held-out generator"]
display(LOSO.round(2))
summary = pd.DataFrame({"leave-one-generator-out (logreg)": res[res.model == "logreg"].set_index("features").auc,
                        "leave-one-source-and-generator-out, mean of 12": LOSO.mean(), "worst of 12": LOSO.min()})
display(summary.round(3))
summary.to_csv(OUT / "loso_summary.csv"); LOSO.to_csv(OUT / "loso_cells.csv")
fig, ax = plt.subplots(figsize=(10, 3.4))
for i, k in enumerate(SETS):
    ax.plot(np.arange(len(LOSO)), LOSO[k], "o-", label=k, alpha=0.8)
ax.set_xticks(np.arange(len(LOSO)), [f"{s}\n{g[:5]}" for s, g in LOSO.index], fontsize=7); ax.axhline(0.5, color="k", ls=":")
ax.set(ylabel="AUC", title="New real source AND new generator in the test fold"); ax.legend(fontsize=7, ncol=3); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2c · A common time base: drop SVD
#
# SVD clips run at 10 fps; every other source runs at 7.5-8 fps in the common view. Every motion feature (pixels per frame, acceleration per frame²) and the surprise horizon (4 frames = 0.4 s vs 0.53 s) depend on that.
# No integer frame step turns 10 fps into 8, and picking uneven frames would add jitter to SVD only. So the clean test is to leave SVD out: the remaining clips share a time base within 7.5-8 fps (a few web clips run at 6-7).

# %%
keep = (tab.generator != "svd").to_numpy()
tk, yk, gk = tab[keep].reset_index(drop=True), y[keep], groups[keep]
folds_k = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=C.SEED).split(tk, yk, gk))
rows = []
for k, cols in SETS.items():
    X = tk[cols].to_numpy(float); p = np.full(len(tk), np.nan)
    for tr, te in folds_k:
        p[te] = models()["logreg"].fit(X[tr], yk[tr]).predict_proba(X[te])[:, 1]
    a, lo, hi = ST.bootstrap_ci(ST.auc, yk, p, ST.ci_groups(tk), N_BOOT)
    rows.append({"features": k, "auc without SVD": a, "lo": lo, "hi": hi} | ST.per_generator_auc(tk, p))
nosvd = pd.DataFrame(rows); display(nosvd.round(3)); nosvd.to_csv(OUT / "cv_no_svd.csv", index=False)
print("eff_fps range without SVD:", tk.eff_fps.min(), "-", tk.eff_fps.max())

# %% [markdown]
# ## 3 · Which features carry the signal?
#
# Two views:
# * **logistic-regression coefficients** on standardised features (mean ± SD across folds): the direction and size of each feature's push;
# * **permutation importance** on the held-out fold: how much the AUC drops when one feature is shuffled.

# %%
cols = SETS["physics + surprise"]
X = tab[cols].to_numpy(float)
coefs, perm = [], []
for tr, te in folds:
    m = models()["logreg"].fit(X[tr], y[tr])
    coefs.append(m[-1].coef_[0])
    if len(np.unique(y[te])) == 2:
        pi = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=5 if QUICK else 20, random_state=C.SEED)
        perm.append(pi.importances_mean)
imp = pd.DataFrame({"feature": cols, "coef_mean": np.mean(coefs, 0), "coef_sd": np.std(coefs, 0),
                    "perm_auc_drop": np.mean(perm, 0) if perm else np.nan}).sort_values("perm_auc_drop", ascending=False)
display(imp.round(3).head(15))
top = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
ax[0].barh(top.feature, top.coef_mean, xerr=top.coef_sd, color=np.where(top.coef_mean > 0, viz.FAKE_C, viz.REAL_C))
ax[0].set_title("logreg coefficient (→ fake)"); ax[1].barh(top.feature, top.perm_auc_drop, color="#4a5568")
ax[1].set_title("permutation importance (AUC drop)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · Zero-shot anomaly view: fit on real clips only
#
# A Gaussian density with Ledoit–Wolf covariance, fitted on real clips; the score is the Mahalanobis distance.
# Real clips are scored leave-scene-out, so no real clip is scored by a density that contains it.
# Fakes are scored by the density fitted on all real clips.

# %%
def mahal_scores(cols):
    Xa = SimpleImputer(strategy="median").fit_transform(tab[cols].to_numpy(float))
    Xa = (Xa - Xa[y == 0].mean(0)) / (Xa[y == 0].std(0) + 1e-9)
    s = np.full(len(tab), np.nan)
    real_idx = np.flatnonzero(y == 0)
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups[real_idx])))).split(real_idx, groups=groups[real_idx]):
        lw = LedoitWolf().fit(Xa[real_idx[tr]])
        s[real_idx[te]] = lw.mahalanobis(Xa[real_idx[te]])
    lw = LedoitWolf().fit(Xa[real_idx])
    s[y == 1] = lw.mahalanobis(Xa[y == 1])
    return s, lw

zs = []
ZS = {}
for set_name in ["flow physics", "surprise", "physics + surprise", "nuisance only"]:
    s, _ = mahal_scores(SETS[set_name])
    ZS[set_name] = s
    a, lo, hi = ST.bootstrap_ci(ST.auc, y, s, cig, N_BOOT)
    zs.append({"features": set_name, "zero-shot AUC": a, "lo": lo, "hi": hi})
display(pd.DataFrame(zs).round(3))
fig, ax = plt.subplots(figsize=(8, 3))
s = ZS["physics + surprise"]
ax.hist(s[y == 0], bins=25, alpha=0.6, color=viz.REAL_C, label="real (leave-scene-out)", density=True)
ax.hist(s[y == 1], bins=25, alpha=0.6, color=viz.FAKE_C, label="generated", density=True)
ax.set(xlabel="Mahalanobis distance to real clips", title="zero-shot: physics + surprise"); ax.legend(); plt.show()

# %% [markdown]
# ## 5 · Per-generator breakdown: which generators are easy, which are hard?

# %%
pg = []
for g in sorted(set(tab[tab.label == "fake"].generator)):
    m = (tab.generator == g) | (tab.label == "real")
    row = {"generator": g, "n": int((tab.generator == g).sum())}
    for key, p in [("cv physics+surprise", OOF[("physics + surprise", "logreg")]), ("cv nuisance", OOF[("nuisance only", "logreg")]),
                   ("zero-shot physics+surprise", ZS["physics + surprise"]), ("zero-shot nuisance", ZS["nuisance only"])]:
        row[key] = ST.auc(y[m], p[m])
    pg.append(row)
pg = pd.DataFrame(pg)
display(pg.round(3))
pg.set_index("generator").drop(columns="n").plot.bar(figsize=(9, 3.2), rot=0); plt.axhline(0.5, color="k", ls=":")
plt.ylabel("AUC vs all real clips"); plt.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.show()

# %%
# And per topic: is a crash easier to catch than a dog?
pc = []
for cat in [t for t in C.TOPIC_ORDER if t in set(tab.topic)]:
    m = ((tab.topic == cat) & tab.on_topic).to_numpy()      # audited fakes only (pvd/audit.py)
    if len(np.unique(y[m])) == 2:
        row = {"topic": cat, "n": int(m.sum()), "n_fake": int(y[m].sum())}
        for k in ["flow physics", "surprise", "nuisance only"]:
            a, lo, hi = ST.bootstrap_ci(ST.auc, y[m], OOF[(k, "logreg")][m], cig[m], N_BOOT)
            row |= {f"cv {k}": a, f"{k} lo": lo, f"{k} hi": hi}
        pc.append(row)
pc = pd.DataFrame(pc)
display(pc.round(2))
if len(pc):
    keys = ["flow physics", "surprise", "nuisance only"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    xs = np.arange(len(pc))
    for i, k in enumerate(keys):
        a = pc[f"cv {k}"].to_numpy()
        ax.errorbar(xs + (i - 1) * 0.22, a, yerr=[a - pc[f"{k} lo"], pc[f"{k} hi"] - a], fmt="o", capsize=3, label=k)
    ax.set_xticks(xs, pc.topic, rotation=20); ax.axhline(0.5, color="k", ls=":")
    ax.set(ylabel="OOF AUC, 95% cluster-bootstrap CI", title="per topic (scores of the global model, split by topic)")
    ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print("Fakes: only clips whose caption shows the topic happening (hand audit, pvd/audit.py). "
      "CI: bootstrap over real scenes and single fake clips; small n_fake means wide intervals.")

# %% [markdown]
# ## 6 · Single suspicious clip report
#
# Inputs: the clip ingested in notebook 00 (`PVD_SUSPICIOUS=/path/to/clip.mp4` to use your own).
# Outputs: all features, their percentiles among real and generated clips, the classifier probability with its spread across folds,
# the zero-shot percentile, the surprise curve with controls, the heatmap video, and a plain-language summary.

# %%
susp = pd.Series(json.loads((C.OUTPUTS / "suspicious.json").read_text())["row"])
s_flow = FT.features_for_row(susp, FT.COMMON, "raft")
s_sur = J.surprise_for_row(susp, CFG, FT.COMMON)
clip = s_flow | J.control_features(s_sur)

# classifier probability: one model per fold -> spread
Xs = np.array([[clip.get(c, np.nan) for c in cols]], float)
ps = [models()["logreg"].fit(X[tr], y[tr]).predict_proba(Xs)[0, 1] for tr, _ in folds]
full = models()["logreg"].fit(X, y)
p_fake = float(full.predict_proba(Xs)[0, 1])
ref_auc = float(res.query("features == 'physics + surprise' and model == 'logreg'").auc.iloc[0])

# zero-shot percentile among real clips
Xa = SimpleImputer(strategy="median").fit(tab[cols].to_numpy(float))
Xr = Xa.transform(tab[cols].to_numpy(float)); mu, sd = Xr[y == 0].mean(0), Xr[y == 0].std(0) + 1e-9
lw = LedoitWolf().fit((Xr[y == 0] - mu) / sd)
s_clip = lw.mahalanobis((Xa.transform(Xs) - mu) / sd)[0]
anom_pct = ST.percentile_of(s_clip, ZS["physics + surprise"][y == 0])

pt = R.percentile_table(clip, tab, cols)
display(pt.sort_values("gap_iqr", ascending=False).round(3).head(15))

# %%
# Exact per-feature contributions of the logistic model (an exact, linear explanation of p_fake)
sc = full[1]; lr = full[-1]
z = (full[0].transform(Xs) - sc.mean_) / sc.scale_
contrib = pd.Series(lr.coef_[0] * z[0], index=cols).sort_values(key=np.abs, ascending=False).head(12).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].barh(contrib.index, contrib.values, color=np.where(contrib.values > 0, viz.FAKE_C, viz.REAL_C))
ax[0].set_title(f"contributions to log-odds (p_fake = {p_fake:.2f})"); ax[0].axvline(0, color="k", lw=0.8)
colors = {"original": viz.REAL_C, "reversed": "#805ad5", "vflip": "#d69e2e", "shuffled": "#e53e3e"}
for k, r in s_sur.items():
    ax[1].plot(r["t"], r["curve"], "o-", color=colors[k], label=f"{k} (max {r['max']:.3f})")
ref_real = tab[tab.label == "real"].jepa_max
ax[1].axhspan(ref_real.quantile(0.05), ref_real.quantile(0.95), color=viz.REAL_C, alpha=0.1, label="real clips 5–95%")
ax[1].set(title="surprise with controls (common view)", xlabel="first predicted frame", ylabel="surprise"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
hm = C.OUTPUTS / "02" / "heatmap_suspicious.mp4"
if hm.exists():
    display(viz.gif_from_video(hm, OUT / "heatmap_suspicious.gif", width=320))

# %%
summary = R.plain_summary(pt, p_fake, (float(np.percentile(ps, 5)), float(np.percentile(ps, 95))), anom_pct, ref_auc, len(tab))
print(summary)
(OUT / "suspicious_report.txt").write_text(summary)

# %% [markdown]
# ## Caveats
#
# * **3 web generators = 3 fake groups.** Leave-one-generator-out has 3 test generators in total, so the AUC CIs are wide and the per-generator numbers are single estimates.
# * **If "nuisance only" scores as high as "physics + surprise", this dataset cannot tell physics from format.** Then the matched image-to-video set (`data/generated_matched/`) is the experiment that decides.
# * **The classifier probability is calibrated to this dataset's class balance**, not to the base rate of fakes in the wild.
# * **A percentile against real clips depends on what "real" covers.** The reference holds Vript web scenes and Physics-IQ lab footage. A real scene type that is in neither will look anomalous.
