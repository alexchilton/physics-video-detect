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
# From the ASVspoof 2019 evaluation plan: what each attack is.
ATTACKS = {"A01": "TTS, neural waveform", "A02": "TTS, vocoder", "A03": "TTS, vocoder", "A04": "TTS, waveform concatenation",
           "A05": "VC, vocoder", "A06": "VC, spectral filtering", "A07": "TTS, vocoder + GAN", "A08": "TTS, neural waveform",
           "A09": "TTS, vocoder", "A10": "TTS, neural waveform", "A11": "TTS, Griffin-Lim", "A12": "TTS, neural waveform",
           "A13": "TTS+VC, waveform concatenation + filtering", "A14": "TTS+VC, vocoder", "A15": "TTS+VC, neural waveform",
           "A16": "TTS, waveform concatenation (= A04)", "A17": "VC, waveform filtering", "A18": "VC, vocoder",
           "A19": "VC, spectral filtering (= A06)"}


def _parts(scenario: str) -> dict:
    return {"train": (f"ASVspoof2019_{scenario}_train", f"ASVspoof2019.{scenario}.cm.train.trn.txt"),
            "dev": (f"ASVspoof2019_{scenario}_dev", f"ASVspoof2019.{scenario}.cm.dev.trl.txt"),
            "eval": (f"ASVspoof2019_{scenario}_eval", f"ASVspoof2019.{scenario}.cm.eval.trl.txt")}


def protocol(part: str, scenario: str = "LA") -> pd.DataFrame:
    """One row per file: speaker, file, env, attack ('bonafide' for real), label (1 = spoof), path, partition.

    LA: env is '-', attack is A01-A19. PA (physical access, replayed speech): env is the simulated
    room (size, reverberation time, talker-to-microphone distance, each a/b/c), attack is two letters
    (attacker-to-talker recording distance, replay device quality)."""
    folder, txt = _parts(scenario)[part]
    root = C.DATA / "asvspoof" / scenario
    p = root / f"ASVspoof2019_{scenario}_cm_protocols" / txt
    df = pd.read_csv(p, sep=" ", header=None, names=["speaker", "file", "env", "attack", "key"])
    df["label"] = (df.key == "spoof").astype(int)
    df["attack"] = df.attack.where(df.label == 1, "bonafide")
    df["path"] = [str(root / folder / "flac" / f"{f}.flac") for f in df.file]
    df["part"] = part
    df["scenario"] = scenario
    return df[["speaker", "file", "env", "attack", "label", "path", "part", "scenario"]]


def load(path: str | Path) -> np.ndarray:
    """Mono float32 samples at 16 kHz.

    About half of the ASVspoof 2019 PA files contain FLAC frames that the current libFLAC (`flac -t` 1.5.0,
    and libsndfile 1.2.2 through it) rejects as "out of bounds" / "lost sync". ffmpeg decodes them, and its output matches
    the MD5 signature stored in the file's STREAMINFO block bit for bit (checked 2026-11-21 on
    PA_T_0000001). So: libsndfile first; on a decoder error, ffmpeg, and the MD5 must match or we raise.
    """
    import soundfile as sf
    try:
        x, sr = sf.read(str(path), dtype="float32")
    except sf.LibsndfileError:
        return _load_ffmpeg_verified(path)
    assert sr == SR, sr
    return x


def _load_ffmpeg_verified(path: str | Path) -> np.ndarray:
    import hashlib
    import subprocess
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    with open(path, "rb") as f:
        head = f.read(42)
    assert head[:4] == b"fLaC" and head[4] & 0x7F == 0, f"no STREAMINFO first in {path}"
    stored = head[26:42]
    if stored != bytes(16) and hashlib.md5(raw).digest() != stored:
        raise ValueError(f"ffmpeg decode of {path} does not match the file's MD5 signature")
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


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


def features(part: str, n_jobs: int = 4, scenario: str = "LA") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Protocol + silence columns, and LFCC statistics of the raw and the silence-trimmed audio.
    Cached under data/asvspoof/features/ (LA files unprefixed, PA files prefixed 'PA_'). CPU only."""
    out = C.DATA / "asvspoof" / "features"
    pre = "" if scenario == "LA" else f"{scenario}_"
    f_tab, f_raw, f_trim = out / f"{pre}{part}.csv", out / f"{pre}{part}_lfcc_raw.npy", out / f"{pre}{part}_lfcc_trim.npy"
    if f_tab.exists():
        return pd.read_csv(f_tab, keep_default_na=False), np.load(f_raw), np.load(f_trim)
    from concurrent.futures import ProcessPoolExecutor
    df = protocol(part, scenario)
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_one, df.path, chunksize=256))
    tab = pd.concat([df.reset_index(drop=True), pd.DataFrame([r[0] for r in res])], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(f_tab, index=False)
    np.save(f_raw, np.stack([r[1] for r in res]).astype(np.float32))
    np.save(f_trim, np.stack([r[2] for r in res]).astype(np.float32))
    return tab, np.load(f_raw), np.load(f_trim)


# ----------------------------------------------------------------- In-the-Wild (Müller et al. 2022)
ITW = C.DATA / "in_the_wild" / "release_in_the_wild"


def in_the_wild_features(n_jobs: int = 4) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """meta.csv (file, speaker, label 1 = spoof) + the same silence columns and LFCC statistics as `features`.
    Cached under data/in_the_wild/features/. CPU only."""
    out = C.DATA / "in_the_wild" / "features"
    f_tab, f_raw, f_trim = out / "itw.csv", out / "itw_lfcc_raw.npy", out / "itw_lfcc_trim.npy"
    if f_tab.exists():
        return pd.read_csv(f_tab, keep_default_na=False), np.load(f_raw), np.load(f_trim)
    from concurrent.futures import ProcessPoolExecutor
    df = pd.read_csv(ITW / "meta.csv")
    df["label"] = (df.label == "spoof").astype(int)
    df["path"] = [str(ITW / f) for f in df.file]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_one, df.path, chunksize=256))
    tab = pd.concat([df.reset_index(drop=True), pd.DataFrame([r[0] for r in res])], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(f_tab, index=False)
    np.save(f_raw, np.stack([r[1] for r in res]).astype(np.float32))
    np.save(f_trim, np.stack([r[2] for r in res]).astype(np.float32))
    return tab, np.load(f_raw), np.load(f_trim)


# ----------------------------------------------------------------- WaveFake (Frank & Schönherr 2021) + LJSpeech
WAVEFAKE = C.DATA / "wavefake"
LJSPEECH = C.DATA / "ljspeech" / "LJSpeech-1.1" / "wavs"
VOCODERS = ["melgan", "melgan_large", "full_band_melgan", "multi_band_melgan", "parallel_wavegan", "waveglow", "hifiGAN"]


def load_resampled(path: str | Path) -> np.ndarray:
    """Mono float32 at 16 kHz from any WAV rate (LJSpeech and WaveFake are 22,050 Hz): polyphase resampling."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def _one_resampled(path: str) -> tuple[dict, np.ndarray, np.ndarray]:
    x = load_resampled(path)
    row = {}
    for t in THRESHOLDS:
        s = silence(x, t)
        row |= {f"lead_s@{int(t)}": s["lead_s"], f"trail_s@{int(t)}": s["trail_s"]}
    row["dur_s"] = len(x) / SR
    xt = trim(x, -40.0)
    row["speech_s"] = len(xt) / SR
    return row, lfcc_stats(x), lfcc_stats(xt)


def wavefake_features(n_jobs: int = 4) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The utterances in data/wavefake/subset_ids.txt: the LJSpeech original (label 0, vocoder 'real') and its copy by
    each of the seven LJSpeech vocoders (label 1). Same silence columns and LFCC statistics as `features`.
    Cached under data/wavefake/features/. CPU only."""
    out = WAVEFAKE / "features"
    f_tab, f_raw, f_trim = out / "wf.csv", out / "wf_lfcc_raw.npy", out / "wf_lfcc_trim.npy"
    if f_tab.exists():
        return pd.read_csv(f_tab, keep_default_na=False), np.load(f_raw), np.load(f_trim)
    from concurrent.futures import ProcessPoolExecutor
    ids = (WAVEFAKE / "subset_ids.txt").read_text().split()
    rows = [{"utt": u, "vocoder": "real", "label": 0, "path": str(LJSPEECH / f"{u}.wav")} for u in ids]
    suffix = {"waveglow": ".wav", "hifiGAN": "_generated.wav"}          # the archive names files differently per vocoder; the rest use _gen.wav
    rows += [{"utt": u, "vocoder": v, "label": 1, "path": str(WAVEFAKE / "generated_audio" / f"ljspeech_{v}" / f"{u}{suffix.get(v, '_gen.wav')}")}
             for v in VOCODERS for u in ids]
    df = pd.DataFrame(rows)
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_one_resampled, df.path, chunksize=128))
    tab = pd.concat([df.reset_index(drop=True), pd.DataFrame([r[0] for r in res])], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(f_tab, index=False)
    np.save(f_raw, np.stack([r[1] for r in res]).astype(np.float32))
    np.save(f_trim, np.stack([r[2] for r in res]).astype(np.float32))
    return tab, np.load(f_raw), np.load(f_trim)
