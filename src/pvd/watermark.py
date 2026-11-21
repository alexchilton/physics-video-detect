"""Audio watermarking helpers for voice tutorial 03 (AudioSeal attack lab).

AudioSeal (San Roman et al., ICML 2024; code and weights MIT, github.com/facebookresearch/audioseal):
a generator adds an inaudible mark carrying a 16-bit message; a detector outputs, for every sample,
the probability that it is marked, plus the decoded bits.

Safety: AudioSeal's own loader calls torch.load(weights_only=False). The checkpoints are pickles.
Their opcodes (checked with pickletools on 2026-11-21) reference only tensors, OrderedDict,
defaultdict, builtins, typing.Any and omegaconf config classes. torch's weights-only unpickler cannot
rebuild a defaultdict, so we load with a RESTRICTED unpickler: find_class returns exactly those
names and raises on anything else (a pickle naming os.system is refused; tested). We patch
AudioSeal's loader to use it, so the library's own architecture code builds the models.
"""
from __future__ import annotations

import pickle
import subprocess
import tempfile
import types
from pathlib import Path

import numpy as np

from . import config as C

SR = 16000
WEIGHTS = C.DATA / "audioseal"
URLS = {"generator_base.pth": "https://huggingface.co/facebook/audioseal/resolve/main/generator_base.pth",
        "detector_base.pth": "https://huggingface.co/facebook/audioseal/resolve/main/detector_base.pth"}
ALLOWED = {("torch._utils", "_rebuild_tensor_v2"), ("torch", "FloatStorage"), ("collections", "OrderedDict"),
           ("collections", "defaultdict"), ("builtins", "list"), ("builtins", "dict"), ("builtins", "int"),
           ("__builtin__", "list"), ("__builtin__", "dict"), ("__builtin__", "long"), ("typing", "Any"),
           ("omegaconf.dictconfig", "DictConfig"), ("omegaconf.listconfig", "ListConfig"),
           ("omegaconf.base", "ContainerMetadata"), ("omegaconf.base", "Metadata"), ("omegaconf.nodes", "AnyNode")}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return super().find_class(module, name)


RESTRICTED_PICKLE = types.SimpleNamespace(Unpickler=_RestrictedUnpickler, load=pickle.load, __name__="restricted_pickle")


def safe_load(path: str | Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=RESTRICTED_PICKLE)


def _local_checkpoint(model_path, device="cpu"):
    """Replacement for audioseal.loader.load_model_checkpoint: local file only, restricted unpickler."""
    name = Path(str(model_path)).name
    f = WEIGHTS / name
    if not f.exists():
        import urllib.request
        assert name in URLS, f"unknown AudioSeal checkpoint {model_path}"
        f.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URLS[name], f)
    return safe_load(f)


_MODELS = None


def models():
    """(generator, detector), 16-bit message, CPU, eval mode."""
    global _MODELS
    if _MODELS is None:
        import audioseal.loader as L
        from audioseal import AudioSeal
        L.load_model_checkpoint = _local_checkpoint
        _MODELS = (AudioSeal.load_generator("audioseal_wm_16bits").eval(),
                   AudioSeal.load_detector("audioseal_detector_16bits").eval())
    return _MODELS


def embed(x: np.ndarray, message: np.ndarray) -> np.ndarray:
    """Marked copy of mono float32 audio x at 16 kHz, carrying a 16-bit message (0/1 array)."""
    import torch
    gen, _ = models()
    with torch.inference_mode():
        t = torch.from_numpy(x).float()[None, None]
        wm = gen.get_watermark(t, SR, message=torch.from_numpy(message).long()[None])
        return (t + wm)[0, 0].numpy()


def detect(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(share of samples called marked, per-sample P(marked), decoded 16 bits)."""
    import torch
    _, det = models()
    with torch.inference_mode():
        res, msg = det(torch.from_numpy(x).float()[None, None], SR)      # res: (1, 2, T), msg: (1, 16) probabilities
        p = res[0, 1].numpy()
        return float((p > 0.5).mean()), p, (msg[0].numpy() > 0.5).astype(int)


# ----------------------------------------------------------------- attacks
def _ffmpeg(x: np.ndarray, args_out: list[str], ext: str, args_back: list[str] | None = None) -> np.ndarray:
    """Encode x (16 kHz mono float) with ffmpeg, decode back to 16 kHz mono float of the same length."""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        src, enc = Path(d) / "in.wav", Path(d) / f"enc.{ext}"
        sf.write(src, x, SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *args_out, str(enc)], check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(enc), *(args_back or []), "-f", "f32le", "-ac", "1",
                              "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).copy()
    return _fit_length(y, len(x))


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def mp3(x, kbps):
    return _ffmpeg(x, ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"], "mp3")


def opus(x, kbps):
    return _ffmpeg(x, ["-c:a", "libopus", "-b:a", f"{kbps}k"], "opus")


def aac(x, kbps):
    return _ffmpeg(x, ["-c:a", "aac", "-b:a", f"{kbps}k"], "m4a")


def phone(x):
    """Telephone line: 8 kHz, G.711 mu-law (what a classic phone call carries)."""
    return _ffmpeg(x, ["-ar", "8000", "-c:a", "pcm_mulaw"], "wav")


def lowpass(x, hz):
    return _ffmpeg(x, ["-af", f"lowpass=f={hz}", "-c:a", "pcm_f32le"], "wav")


def resample(x, sr):
    return _ffmpeg(x, ["-ar", str(sr), "-c:a", "pcm_f32le"], "wav")


def speed(x, factor):
    """Time stretch without pitch change (ffmpeg atempo); length differs, so it is not cut to len(x)."""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.wav"
        sf.write(src, x, SR, subtype="FLOAT")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-af", f"atempo={factor}", "-f", "f32le", "-ac", "1",
                              "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def noise(x, snr_db, rng):
    p = np.mean(x ** 2)
    return (x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)


_ENCODEC = None


def encodec(x, kbps):
    """Neural codec round trip: EnCodec 24 kHz (Meta, MIT) at 1.5 / 3 / 6 kbps, via transformers."""
    global _ENCODEC
    import torch
    from transformers import AutoProcessor, EncodecModel
    if _ENCODEC is None:
        _ENCODEC = (EncodecModel.from_pretrained("facebook/encodec_24khz").eval(), AutoProcessor.from_pretrained("facebook/encodec_24khz"))
    m, proc = _ENCODEC
    x24 = resample_np(x, SR, 24000)
    inp = proc(raw_audio=x24, sampling_rate=24000, return_tensors="pt")
    with torch.inference_mode():
        enc = m.encode(inp["input_values"], inp["padding_mask"], bandwidth=float(kbps))
        y = m.decode(enc.audio_codes, enc.audio_scales, inp["padding_mask"])[0][0, 0].numpy()
    return _fit_length(resample_np(y, 24000, SR).astype(np.float32), len(x))


def resample_np(x, sr_in, sr_out):
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def snr_db(clean: np.ndarray, other: np.ndarray) -> float:
    """How much an attack changed the audio: SNR of `other` against `clean` (higher = closer)."""
    n = min(len(clean), len(other))
    e = clean[:n] - other[:n]
    return float(10 * np.log10(np.sum(clean[:n] ** 2) / (np.sum(e ** 2) + 1e-12)))


def _mel_fb(n_mels: int, n_fft: int) -> np.ndarray:
    def hz2mel(h): return 2595 * np.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / SR)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


def _log_mel(x: np.ndarray, n_mels: int = 64, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    x = np.pad(x.astype(np.float64), (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return 10 * np.log10(power @ _mel_fb(n_mels, n_fft).T + 1e-10).T


def mel_distance(clean: np.ndarray, other: np.ndarray, n_mels: int = 64) -> float:
    """Phase-blind quality measure: mean |difference| of log-mel spectrograms in dB (0 = same spectrum).

    Waveform SNR punishes a neural codec that rebuilds the sound with new phase even when it sounds the
    same; a log-mel distance compares what the ear mostly hears (energy per band over time). If the
    lengths differ (time stretch), the attacked spectrogram is resampled to the clean one's frames.
    Bins more than 80 dB below the loudest are floored, so silence does not dominate.
    """
    a, b = _log_mel(clean, n_mels), _log_mel(other, n_mels)
    if b.shape[1] != a.shape[1]:
        idx = np.linspace(0, b.shape[1] - 1, a.shape[1])
        b = np.stack([np.interp(idx, np.arange(b.shape[1]), row) for row in b])
    floor = a.max() - 80
    return float(np.mean(np.abs(np.maximum(a, floor) - np.maximum(b, floor))))
