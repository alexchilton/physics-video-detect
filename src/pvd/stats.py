"""Honest statistics: effect sizes, cluster bootstrap CIs, AUC with CIs, percentiles.

Clips are NOT independent: three camera perspectives and two takes of one Physics-IQ scene
share almost everything. So every bootstrap here resamples GROUPS (scenes / generators),
not clips, when a group column is given. A clip-level bootstrap would give CIs that are
too narrow by roughly sqrt(clips per group).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """(mean_b - mean_a) / pooled std. Positive = b (fake) larger."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    if sp < 1e-9:          # a constant feature (e.g. native resolution of all real clips): d is undefined
        return np.nan
    return float((b.mean() - a.mean()) / sp)


def _resample_idx(groups: np.ndarray | None, n: int, rng) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, n)
    ug, inv = np.unique(groups, return_inverse=True)
    pick = rng.choice(ug, len(ug), replace=True)
    # members of each group in ascending index order, looked up once (was a full scan per pick: O(n * groups))
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv, minlength=len(ug)))[:-1])
    return np.concatenate([members[k] for k in np.searchsorted(ug, pick)])


def bootstrap_ci(fn, y: np.ndarray, x: np.ndarray, groups: np.ndarray | None = None,
                 n_boot: int = 2000, alpha: float = 0.05, seed: int = C.SEED) -> tuple[float, float, float]:
    """Point estimate and (1-alpha) percentile CI of fn(y, x) under a (cluster) bootstrap.

    Resamples are stratified: real and fake groups are resampled separately, so every
    resample has both classes.
    """
    rng = np.random.default_rng(seed)
    y, x = np.asarray(y), np.asarray(x, float)
    point = fn(y, x)
    if groups is not None:
        for c in np.unique(y):
            k = len(np.unique(np.asarray(groups)[y == c]))
            if k < 5:
                import warnings
                warnings.warn(f"bootstrap_ci: class {c} has only {k} clusters; the CI is about the min-max "
                              f"of {k} cluster estimates, not a 95% interval. Use ci_groups() or per-cluster values.")
    vals = []
    idx_by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    for _ in range(n_boot):
        parts = []
        for idx in idx_by_class:
            g = groups[idx] if groups is not None else None
            parts.append(idx[_resample_idx(g, len(idx), rng)])
        i = np.concatenate(parts)
        v = fn(y[i], x[i])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return point, np.nan, np.nan
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC with fake = 1. NaN scores are dropped."""
    y, s = np.asarray(y), np.asarray(s, float)
    ok = np.isfinite(s)
    if len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok]))


def d_fn(y, x):
    return cohens_d(x[y == 0], x[y == 1])


def feature_table(df: pd.DataFrame, features: list[str], label: str = "label", group: str | None = "group",
                  n_boot: int = 1000) -> pd.DataFrame:
    """One row per feature: real/fake medians, Cohen's d with CI, AUC with CI.

    AUC < 0.5 means the feature is LOWER for fakes; |AUC - 0.5| is the separation.
    """
    y = (df[label] == "fake").astype(int).to_numpy()
    # group="group" means the manifest groups; fakes are then resampled as single clips (see ci_groups)
    g = ci_groups(df) if group == "group" else (df[group].to_numpy() if group else None)
    rows = []
    for f in features:
        x = df[f].to_numpy(float)
        d, dlo, dhi = bootstrap_ci(d_fn, y, x, g, n_boot)
        a, alo, ahi = bootstrap_ci(auc, y, x, g, n_boot)
        rows.append({"feature": f, "real_median": np.nanmedian(x[y == 0]), "fake_median": np.nanmedian(x[y == 1]),
                     "cohens_d": d, "d_lo": dlo, "d_hi": dhi, "auc": a, "auc_lo": alo, "auc_hi": ahi,
                     "n_real": int(np.isfinite(x[y == 0]).sum()), "n_fake": int(np.isfinite(x[y == 1]).sum())})
    t = pd.DataFrame(rows)
    t["sep"] = (t.auc - 0.5).abs()
    return t.sort_values("sep", ascending=False).reset_index(drop=True)


def percentile_of(value: float, ref: np.ndarray) -> float:
    """Percent of reference values <= value (mid-rank for ties)."""
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    if not len(ref) or not np.isfinite(value):
        return np.nan
    return float(100 * ((ref < value).mean() + 0.5 * (ref == value).mean()))


def ci_groups(df: pd.DataFrame) -> np.ndarray:
    """Bootstrap groups for real-vs-fake AUCs: scenes for real clips, single clips for fakes.

    With only 3 generators, resampling generators gives a CI that is just the min-max of 3 numbers
    (review 2026-11-21). So the CI covers sampling noise WITHIN the generators we have, and the
    spread BETWEEN generators is reported separately by per_generator_auc().
    """
    return np.where(df.label.to_numpy() == "fake", "clip:" + df.clip_id.astype(str).to_numpy(), df.group.astype(str).to_numpy())


def per_generator_auc(df: pd.DataFrame, score: np.ndarray) -> dict:
    """AUC of each generator's fakes against ALL real clips."""
    y = (df.label == "fake").to_numpy().astype(int)
    score = np.asarray(score, float)
    out = {}
    for g in sorted(df.loc[df.label == "fake", "generator"].unique()):
        m = (df.label == "real").to_numpy() | (df.generator == g).to_numpy()
        out[g] = auc(y[m], score[m])
    return out
