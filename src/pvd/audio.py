"""Voice-spoofing helpers for the voice/ tutorials (ASVspoof 2019 LA).

ASVspoof 2019 "logical access" (LA): 16 kHz FLAC utterances of VCTK speakers, either bona fide
(real) or spoofed by text-to-speech (TTS) or voice conversion (VC). Train and dev use attacks A01-A06;
eval uses A07-A19, most of them unseen (A16 = A04 and A19 = A06 are repeats). Speakers do not overlap
between the three partitions. Licence: ODC-By (LICENSE_text.txt on Edinburgh DataShare).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ROOT = C.DATA / "asvspoof" / "LA"
SR = 16000
PARTS = {"train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
         "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
         "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt")}
# From the ASVspoof 2019 evaluation plan: what each attack is.
ATTACKS = {"A01": "TTS, neural waveform", "A02": "TTS, vocoder", "A03": "TTS, vocoder", "A04": "TTS, waveform concatenation",
           "A05": "VC, vocoder", "A06": "VC, spectral filtering", "A07": "TTS, vocoder + GAN", "A08": "TTS, neural waveform",
           "A09": "TTS, vocoder", "A10": "TTS, neural waveform", "A11": "TTS, Griffin-Lim", "A12": "TTS, neural waveform",
           "A13": "TTS+VC, waveform concatenation + filtering", "A14": "TTS+VC, vocoder", "A15": "TTS+VC, neural waveform",
           "A16": "TTS, waveform concatenation (= A04)", "A17": "VC, waveform filtering", "A18": "VC, vocoder",
           "A19": "VC, spectral filtering (= A06)"}


def protocol(part: str) -> pd.DataFrame:
    """One row per file: speaker, file, attack ('-' for bona fide), label (1 = spoof), path, partition."""
    folder, txt = PARTS[part]
    p = ROOT / "ASVspoof2019_LA_cm_protocols" / txt
    df = pd.read_csv(p, sep=" ", header=None, names=["speaker", "file", "env", "attack", "key"])
    df["label"] = (df.key == "spoof").astype(int)
    df["attack"] = df.attack.where(df.label == 1, "bonafide")
    df["path"] = [str(ROOT / folder / "flac" / f"{f}.flac") for f in df.file]
    df["part"] = part
    return df[["speaker", "file", "attack", "label", "path", "part"]]


def load(path: str | Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, sr
    return x


# ----------------------------------------------------------------- silence
def frame_db(x: np.ndarray, frame: int = 320, hop: int = 160) -> np.ndarray:
    """Energy per 20 ms frame (10 ms hop), in dB relative to the loudest frame of the file."""
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    e = (x[idx] ** 2).mean(1) + 1e-12
    db = 10 * np.log10(e)
    return db - db.max()


def silence(x: np.ndarray, thr_db: float = -40.0, hop: int = 160) -> dict:
    """Leading and trailing silence (seconds) and total duration: the three-number 'detector'.

    A frame is speech if its energy is within thr_db of the file's loudest frame. The same rule
    is applied to bona fide and spoofed files.
    """
    db = frame_db(x, hop=hop)
    on = np.flatnonzero(db > thr_db)
    dur = len(x) / SR
    if not len(on):
        return {"lead_s": dur, "trail_s": dur, "dur_s": dur}
    return {"lead_s": on[0] * hop / SR, "trail_s": max(0.0, dur - (on[-1] + 2) * hop / SR), "dur_s": dur}


def trim(x: np.ndarray, thr_db: float = -40.0, hop: int = 160) -> np.ndarray:
    """Cut the leading and trailing silence found by silence()."""
    db = frame_db(x, hop=hop)
    on = np.flatnonzero(db > thr_db)
    if not len(on):
        return x
    return x[on[0] * hop: (on[-1] + 2) * hop]


# ----------------------------------------------------------------- LFCC
def lfcc(x: np.ndarray, n_fft: int = 512, hop: int = 160, n_filt: int = 20, n_ceps: int = 20) -> np.ndarray:
    """Linear-frequency cepstral coefficients (the ASVspoof 2019 baseline front end), (frames, 3*n_ceps)
    with deltas and double deltas. Linear (not mel) filters keep the high frequencies where vocoders
    leave traces."""
    from scipy.fft import dct
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    edges = np.linspace(0, spec.shape[1] - 1, n_filt + 2)
    fb = np.zeros((n_filt, spec.shape[1]))
    k = np.arange(spec.shape[1])
    for i in range(n_filt):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((k - l) / (c - l), (r - k) / (r - c)), 0, None)
    ce = dct(np.log(spec @ fb.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_ceps]
    d1 = np.gradient(ce, axis=0)
    d2 = np.gradient(d1, axis=0)
    return np.concatenate([ce, d1, d2], 1)


def lfcc_stats(x: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of each LFCC over time: one 120-number vector per file."""
    f = lfcc(x)
    return np.concatenate([f.mean(0), f.std(0)])


# ----------------------------------------------------------------- metrics
def eer(y: np.ndarray, score: np.ndarray) -> float:
    """Equal error rate: the threshold where false accepts = false rejects (ASVspoof's main metric). Lower is better; 0.5 = chance."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, score)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


# ----------------------------------------------------------------- cached features for a partition
THRESHOLDS = (-30.0, -40.0, -50.0)


def _one(path: str) -> tuple[dict, np.ndarray, np.ndarray]:
    x = load(path)
    row = {}
    for t in THRESHOLDS:
        s = silence(x, t)
        row |= {f"lead_s@{int(t)}": s["lead_s"], f"trail_s@{int(t)}": s["trail_s"]}
    row["dur_s"] = len(x) / SR
    xt = trim(x, -40.0)
    row["speech_s"] = len(xt) / SR
    return row, lfcc_stats(x), lfcc_stats(xt)


def features(part: str, n_jobs: int = 4) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Protocol + silence columns, and LFCC statistics of the raw and the silence-trimmed audio.
    Cached under data/asvspoof/features/. n_jobs processes (CPU)."""
    out = C.DATA / "asvspoof" / "features"
    f_tab, f_raw, f_trim = out / f"{part}.csv", out / f"{part}_lfcc_raw.npy", out / f"{part}_lfcc_trim.npy"
    if f_tab.exists():
        return pd.read_csv(f_tab), np.load(f_raw), np.load(f_trim)
    from concurrent.futures import ProcessPoolExecutor
    df = protocol(part)
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_one, df.path, chunksize=256))
    tab = pd.concat([df.reset_index(drop=True), pd.DataFrame([r[0] for r in res])], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(f_tab, index=False)
    np.save(f_raw, np.stack([r[1] for r in res]).astype(np.float32))
    np.save(f_trim, np.stack([r[2] for r in res]).astype(np.float32))
    return tab, np.load(f_raw), np.load(f_trim)
