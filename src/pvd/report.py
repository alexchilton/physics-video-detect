"""Single suspicious clip: every feature, its percentile against real and generated clips,
the surprise curve with its controls, and a plain-language summary that states its own
uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as ST

# Direction in which a feature is "more fake-like", measured on the reference data, not assumed.


def percentile_table(clip: dict, ref: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """For each feature: clip value, percentile among reals, percentile among fakes, and which
    class median it is closer to (in units of the pooled IQR)."""
    rows = []
    real, fake = ref[ref.label == "real"], ref[ref.label == "fake"]
    for f in features:
        v = clip.get(f, np.nan)
        r, k = real[f].dropna().to_numpy(), fake[f].dropna().to_numpy()
        if not len(r) or not len(k):
            continue
        iqr = np.subtract(*np.percentile(np.r_[r, k], [75, 25])) + 1e-12
        rows.append({"feature": f, "value": v, "pct_vs_real": ST.percentile_of(v, r),
                     "pct_vs_fake": ST.percentile_of(v, k), "real_median": np.median(r),
                     "fake_median": np.median(k),
                     "closer_to": "real" if abs(v - np.median(r)) < abs(v - np.median(k)) else "fake",
                     "gap_iqr": abs(np.median(r) - np.median(k)) / iqr})
    return pd.DataFrame(rows)


def plain_summary(pt: pd.DataFrame, p_fake: float | None, p_fake_ci: tuple | None, anomaly_pct: float | None,
                  ref_auc: float | None, n_ref: int) -> str:
    """Plain English, one idea per sentence, with the uncertainty stated."""
    lines = []
    informative = pt[pt.gap_iqr > 0.5]
    if p_fake is not None:
        ci = f" (90% interval over CV folds {p_fake_ci[0]:.2f}-{p_fake_ci[1]:.2f})" if p_fake_ci else ""
        lines.append(f"The classifier gives this clip a fake probability of {p_fake:.2f}{ci}.")
    if ref_auc is not None:
        lines.append(f"On held-out generators that classifier reached AUC {ref_auc:.2f}; "
                     "a new generator can do worse.")
    if anomaly_pct is not None:
        lines.append(f"Against real clips only, its anomaly score is at the {anomaly_pct:.0f}th percentile "
                     f"of real clips (100 = more unusual than every real clip).")
    n_fake = int((informative.closer_to == "fake").sum())
    lines.append(f"{n_fake} of {len(informative)} features that separate the reference classes "
                 f"(median gap > 0.5 IQR) sit closer to the generated clips.")
    lines.append(f"The reference set has only {n_ref} clips from few sources, so percentiles are coarse.")
    lines.append("None of this locates a manipulation. Heatmaps show where the model's prediction failed, "
                 "which also happens on real but unusual content.")
    return "\n".join(lines)
