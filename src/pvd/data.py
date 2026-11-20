"""Normalise clips, build the manifest, pair self-generated fakes, ingest one suspicious clip.

Normalisation = same fps, same short side, same max length, same codec and CRF for every
clip, real or fake. This removes the *last* compression step as a confound. It cannot remove
earlier ones: an internet fake was already compressed by its generator's pipeline.
That is why the manifest keeps the native resolution, fps and duration of every clip.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import config as C
from .download import N_PIQ_SCENES, keywords_in, parse_piq_name

MANIFEST_COLUMNS = [
    "clip_id", "path", "label", "source", "generator", "scenario", "scenario_id", "take_num",
    "perspective", "category", "keywords", "caption", "group", "pair_id",
    "native_w", "native_h", "native_fps", "native_duration", "fps", "n_frames", "upscale", "src_path",
]


# ----------------------------------------------------------------- ffmpeg helpers
def probe(path: str | Path) -> dict:
    """Width, height, fps, duration and frame count of a video (ffprobe)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": num / den,
            "duration": float(d["format"].get("duration", 0.0)), "frames": int(s.get("nb_read_packets", 0))}


def normalise(src: str | Path, dst: str | Path, fps: int = C.FPS, seconds: float = C.CLIP_SECONDS,
              short_side: int = C.SHORT_SIDE, crf: int = C.CRF, start: float = 0.0) -> Path:
    """Re-encode one clip: fps, short side, max length, H.264 at fixed CRF, no audio."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    scale = (f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'"
             ":flags=bicubic")
    out_fps = decimated_fps(probe(src)["fps"], fps)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start}", "-i", str(src), "-t", f"{seconds}",
           "-vf", f"fps={out_fps},{scale},format=yuv420p", "-c:v", C.CODEC, "-crf", str(crf),
           "-preset", C.PRESET, "-an", str(dst)]
    subprocess.run(cmd, check=True)
    return dst


def decimated_fps(native: float, target: float = C.FPS) -> float:
    """Output fps = native / n for the integer n that gets closest to target, n >= 1.

    Never upsample in time: duplicated frames give zero flow on every other pair, which looks
    exactly like a periodic flicker. Never drop frames unevenly (24 -> 16 keeps 2 of every 3
    frames): that injects a judder at fps/2. So 30 -> 15, 24 -> 12, 16 -> 16, 8 -> 8.
    """
    n = max(1, int(round(native / target)))
    return round(native / n, 3)


def load_video(path: str | Path, max_frames: int | None = None, gray: bool = False) -> np.ndarray:
    """Decode to uint8 array (T, H, W, 3) RGB, or (T, H, W) if gray."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY if gray else cv2.COLOR_BGR2RGB)
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return np.stack(frames)


def _clip_id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def piq_category(scenario: str) -> str:
    """gas (smoke, flame), liquid, or non_fluid (solid mechanics, optics, magnetism)."""
    if scenario in C.SMOKE_SCENARIOS:
        return "gas"
    if scenario in C.LIQUID_SCENARIOS:
        return "liquid"
    return "non_fluid"


def _row(src: Path, dst: Path, **meta) -> dict:
    n, d = probe(src), probe(dst)
    short = min(n["w"], n["h"])
    row = {k: None for k in MANIFEST_COLUMNS}
    row.update(meta)
    row.update(path=str(dst.relative_to(C.ROOT)) if dst.is_relative_to(C.ROOT) else str(dst),
               src_path=str(src), native_w=n["w"], native_h=n["h"], native_fps=round(n["fps"], 3),
               native_duration=round(n["duration"], 3), n_frames=d["frames"], fps=round(d["fps"], 3),
               upscale=round(C.SHORT_SIDE / short, 3))
    return row


# ----------------------------------------------------------------- sources
def physics_iq_rows(root: Path | None = None, rebuild: bool = False) -> list[dict]:
    root = root or C.RAW / "physics_iq"
    rows = []
    vids = sorted((root / "split-videos" / "testing").rglob("*.mp4"))
    for src in tqdm(vids, desc="normalise physics-iq"):
        p = parse_piq_name(src.name)
        if not p:
            continue
        cid = _clip_id("piq", p["id"])
        dst = C.CLIPS / "physics_iq" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst)
        scene_id = p["id"] if p["take"] == 1 else p["id"] - N_PIQ_SCENES   # take-1 id names the scene
        rows.append(_row(src, dst, clip_id=cid, label="real", source="physics_iq", generator="real",
                         scenario=p["scenario"], scenario_id=scene_id, take_num=p["take"],
                         perspective=p["perspective"], category=piq_category(p["scenario"]),
                         keywords="", caption=p["scenario"].replace("-", " "),
                         group=f"piq:{p['scenario']}", pair_id=f"piq{scene_id:04d}"))
    return rows


def genvidbench_rows(root: Path | None = None, rebuild: bool = False) -> list[dict]:
    root = root or C.RAW / "genvidbench"
    sel_file = root / "selection.json"
    if not sel_file.exists():
        return []
    rows = []
    for s in tqdm(json.loads(sel_file.read_text()), desc="normalise genvidbench"):
        src = Path(s["path"])
        if not src.exists():
            continue
        cid = _clip_id("gvb", s["generator"], s["member"])
        dst = C.CLIPS / "genvidbench" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst)
        rows.append(_row(src, dst, clip_id=cid, label="fake", source="genvidbench",
                         generator=s["generator"], scenario="web:" + s["keywords"].split(";")[0],
                         keywords=s["keywords"], caption=s["caption"],
                         category=s["category"],
                         group=f"gvb:{s['generator']}", pair_id=None))
    return rows


ID_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")


def match_generated(path: Path, piq_rows: list[dict]) -> dict | None:
    """Find the Physics-IQ scene a self-generated fake belongs to.

    Accepted names (any of): '0139_veo.mp4', 'paper-smoke_left_kling.mp4',
    '0139_switch-frames_anyFPS_perspective-left_trimmed-paper-smoke.mp4'.
    The 4-digit Physics-IQ take-1 id wins; otherwise scenario + perspective words.
    """
    name = path.stem.lower()
    by_id = {r["scenario_id"]: r for r in piq_rows if r["take_num"] == 1}
    m = ID_RE.search(name)
    if m and int(m.group(1)) in by_id:
        return by_id[int(m.group(1))]
    for r in by_id.values():
        if r["scenario"] in name and r["perspective"] in name:
            return r
    return None


def generated_matched_rows(piq_rows: list[dict], folder: Path | None = None, rebuild: bool = False) -> list[dict]:
    """Your own image-to-video fakes: data/generated_matched/<generator>/<file>.mp4."""
    folder = folder or C.GENERATED_MATCHED
    rows, unmatched = [], []
    for src in sorted(folder.rglob("*.mp4")):
        gen = src.parent.name if src.parent != folder else "unknown_i2v"
        real = match_generated(src, piq_rows)
        if real is None:
            unmatched.append(src.name)
            continue
        cid = _clip_id("self", gen, src.name)
        dst = C.CLIPS / "generated_matched" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst)
        rows.append(_row(src, dst, clip_id=cid, label="fake", source="self_generated", generator=gen,
                         scenario=real["scenario"], scenario_id=real["scenario_id"], take_num=None,
                         perspective=real["perspective"], category=real["category"], keywords="",
                         caption=real["caption"], group=real["group"], pair_id=real["pair_id"]))
    if unmatched:
        print(f"WARNING: {len(unmatched)} generated clips could not be paired (name needs the 4-digit "
              f"Physics-IQ id or scenario+perspective): {unmatched[:5]}")
    return rows


def build_manifest(rebuild: bool = False) -> pd.DataFrame:
    piq = physics_iq_rows(rebuild=rebuild)
    rows = piq + genvidbench_rows(rebuild=rebuild) + generated_matched_rows(piq, rebuild=rebuild)
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df.to_csv(C.MANIFEST, index=False)
    return df


def load_manifest(quick: bool = False, n_quick: int = 10, seed: int = C.SEED) -> pd.DataFrame:
    """Manifest, optionally cut to a balanced QUICK subset (half real, half fake when possible)."""
    df = pd.read_csv(C.MANIFEST)
    if not quick:
        return df
    real, fake = df[df.label == "real"], df[df.label == "fake"]
    k_fake = min(len(fake), n_quick // 2)
    # QUICK keeps take-1/take-2 pairs together so the noise-floor plot still has pairs.
    real_pairs = real[real["take_num"] == 1].sample(min(len(real[real["take_num"] == 1]), max(1, (n_quick - k_fake) // 2)),
                                             random_state=seed)
    real_q = real[real.pair_id.isin(real_pairs.pair_id)]
    fake_q = fake.groupby("generator", group_keys=False).apply(
        lambda g: g.sample(min(len(g), max(1, k_fake // fake.generator.nunique())), random_state=seed)
    ) if k_fake else fake.iloc[:0]
    return pd.concat([real_q, fake_q]).reset_index(drop=True)


def ingest_single(path: str | Path, name: str | None = None) -> dict:
    """Normalise one arbitrary MP4 exactly like the dataset. Returns a manifest-style row.

    The row is NOT added to the manifest: the suspicious clip must never leak into the
    reference distributions it is compared against.
    """
    src = Path(path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    cid = _clip_id("single", src, src.stat().st_mtime)
    dst = C.CLIPS / "single" / f"{cid}.mp4"
    if not dst.exists():
        normalise(src, dst)
    return _row(src, dst, clip_id=cid, label="unknown", source="single", generator="unknown",
                scenario=name or src.stem, keywords=";".join(keywords_in(src.stem)), caption=src.stem,
                category="unknown", group="single", pair_id=None)


def common_view(frames: np.ndarray, fps: float, target_fps: float, seconds: float | None = None) -> np.ndarray:
    """Integer-subsample a clip to ~target_fps and cut it to `seconds`.

    Used so that every clip in a comparison is seen at the same fps and length. Without the
    length cut, max-over-windows statistics (like max surprise) grow with clip length alone.
    """
    step = max(1, int(round(fps / target_fps)))
    out = frames[::step]
    if seconds is not None:
        out = out[: int(round(seconds * fps / step))]
    return out
