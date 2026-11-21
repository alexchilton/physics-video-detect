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

# Seconds of video kept BEFORE an annotated event (Nexar collision, UCF-Crime event start).
# The COMMON view analyses only the first 14 frames (~1.9 s), so the event must sit inside them.
# Was 3.5 s (Nexar) and 1.5 s (UCF): no Nexar clip contained its crash (review 2026-11-21).
PRE_EVENT_S = 1.0

MANIFEST_COLUMNS = [
    "clip_id", "path", "label", "source", "generator", "scenario", "scenario_id", "take_num",
    "perspective", "topic", "keywords", "caption", "group", "pair_id",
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


PIQ_RIGID = re.compile(r"ball|domino|fall|roll|collid|block|marble|cradle|weight|duck|stack|train|mug-breaks|orange|paper")


def piq_topic(scenario: str) -> str:
    """Physics-IQ scene -> topic: gas (smoke, flame), liquid, falling_rigid (balls, dominos,
    collisions, falling objects), or other (optics, magnetism, static scenes)."""
    if scenario in C.SMOKE_SCENARIOS:
        return "gas"
    if scenario in C.LIQUID_SCENARIOS:
        return "liquid"
    if PIQ_RIGID.search(scenario) and "light-on" not in scenario and "magnet" not in scenario:
        return "falling_rigid"
    return "other"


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
    # 40 of 198 take-2 files in the Physics-IQ bucket are byte-identical copies of take 1
    # (measured 2026-11-20 via the bucket's md5 metadata). A copy is not a second take: it would
    # fake a zero noise floor. Such take-2 files are dropped.
    md5 = {src: hashlib.md5(src.read_bytes()).hexdigest() for src in vids}
    take1 = {}
    for src in vids:
        p = parse_piq_name(src.name)
        if p and p["take"] == 1:
            take1[(p["id"], p["perspective"])] = md5[src]
    dropped = []
    for src in tqdm(vids, desc="normalise physics-iq"):
        p = parse_piq_name(src.name)
        if not p:
            continue
        if p["take"] == 2 and take1.get((p["id"] - N_PIQ_SCENES, p["perspective"])) == md5[src]:
            dropped.append(src.name)
            continue
        cid = _clip_id("piq", p["id"])
        dst = C.CLIPS / "physics_iq" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst)
        scene_id = p["id"] if p["take"] == 1 else p["id"] - N_PIQ_SCENES   # take-1 id names the scene
        rows.append(_row(src, dst, clip_id=cid, label="real", source="physics_iq", generator="real",
                         scenario=p["scenario"], scenario_id=scene_id, take_num=p["take"],
                         perspective=p["perspective"], topic=piq_topic(p["scenario"]),
                         keywords="", caption=p["scenario"].replace("-", " "),
                         group=f"piq:{p['scenario']}", pair_id=f"piq{scene_id:04d}"))
    print(f"Physics-IQ: dropped {len(dropped)} take-2 files that are byte-identical to take 1")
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
                         generator=s["generator"], scenario="web:" + s["topic"],
                         keywords=s["keywords"], caption=s["caption"],
                         topic=s["topic"],
                         group=f"gvb:{s['generator']}", pair_id=None))
    return rows


def vript_rows(root: Path | None = None, rebuild: bool = False) -> list[dict]:
    """Real web clips (Vript, streamed prefix). Grouped by YouTube video: scenes cut from one
    video are not independent and must stay on one side of a CV split."""
    root = root or C.RAW / "vript"
    sel_file = root / "selection.json"
    if not sel_file.exists():
        return []
    rows = []
    for s in tqdm(json.loads(sel_file.read_text()), desc="normalise vript"):
        src = Path(s["path"])
        cid = _clip_id("vript", s["member"])
        dst = C.CLIPS / "vript" / f"{cid}.mp4"
        try:
            if rebuild or not dst.exists():
                normalise(src, dst)
            rows.append(_row(src, dst, clip_id=cid, label="real", source="vript", generator="real_web",
                             scenario="web:" + s["topic"], keywords=s["keywords"], caption=s["caption"],
                             topic=s["topic"], group=f"vript:{s['youtube_id']}", pair_id=None))
        except Exception as e:  # noqa: BLE001 - a broken real clip is skipped and reported, never replaced
            print(f"skip {src.name}: {type(e).__name__}")
    return rows


def nexar_rows(root: Path | None = None, rebuild: bool = False) -> list[dict]:
    """Real dashcam collisions: the 5 s window from PRE_EVENT_S before the annotated event."""
    root = root or C.RAW / "nexar"
    sel_file = root / "selection.json"
    if not sel_file.exists():
        return []
    rows = []
    for s in tqdm(json.loads(sel_file.read_text()), desc="normalise nexar"):
        src = Path(s["path"])
        cid = _clip_id("nexar", s["member"], f"pre{PRE_EVENT_S}")
        dst = C.CLIPS / "nexar" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst, start=max(0.0, s["time_of_event"] - PRE_EVENT_S))
        rows.append(_row(src, dst, clip_id=cid, label="real", source="nexar", generator="real_dashcam",
                         scenario="dashcam:crash", keywords="collision", caption=s["caption"], topic="crash",
                         group=f"nexar:{s['member']}", pair_id=None))
    return rows


def ucf_rows(root: Path | None = None, rebuild: bool = False) -> list[dict]:
    """Real CCTV clips (UCF-Crime, 320x240). Event clips: the 5 s from PRE_EVENT_S before the annotated
    event start. Normal clips: the 5 s starting at 30 % of the video."""
    root = root or C.RAW / "ucf_crime"
    sel_file = root / "selection.json"
    if not sel_file.exists():
        return []
    rows = []
    for s in tqdm(json.loads(sel_file.read_text()), desc="normalise ucf"):
        src = Path(s["path"])
        if not src.exists():
            continue
        info = probe(src)
        if s["event_start_frame"] is not None:
            start = max(0.0, s["event_start_frame"] / info["fps"] - PRE_EVENT_S)
        else:
            start = max(0.0, 0.3 * info["duration"])
        cid = _clip_id("ucf", s["member"], f"pre{PRE_EVENT_S}") if s["event_start_frame"] is not None else _clip_id("ucf", s["member"])
        dst = C.CLIPS / "ucf_crime" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst, start=start)
        rows.append(_row(src, dst, clip_id=cid, label="real", source="ucf_crime", generator="real_cctv",
                         scenario=f"cctv:{s['cls']}", keywords=s["cls"], caption=s["caption"], topic=s["topic"],
                         group=f"ucf:{s['member']}", pair_id=None))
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
                         perspective=real["perspective"], topic=real["topic"], keywords="",
                         caption=real["caption"], group=real["group"], pair_id=real["pair_id"]))
    if unmatched:
        print(f"WARNING: {len(unmatched)} generated clips could not be paired (name needs the 4-digit "
              f"Physics-IQ id or scenario+perspective): {unmatched[:5]}")
    return rows


def build_manifest(rebuild: bool = False) -> pd.DataFrame:
    piq = physics_iq_rows(rebuild=rebuild)
    rows = piq + vript_rows(rebuild=rebuild) + nexar_rows(rebuild=rebuild) + ucf_rows(rebuild=rebuild) + genvidbench_rows(rebuild=rebuild) + generated_matched_rows(piq, rebuild=rebuild)
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df.to_csv(C.MANIFEST, index=False)
    return df


def load_manifest(quick: bool = False, n_quick: int = 12, seed: int = C.SEED) -> pd.DataFrame:
    """Manifest, optionally cut to a QUICK subset.

    QUICK: about n_quick/2 fakes, round-robin over topic x generator; about n_quick/2 real web
    clips with the same topics; plus 2 Physics-IQ take-1/take-2 pairs for the noise-floor plots.
    """
    df = pd.read_csv(C.MANIFEST)
    if not quick:
        return df

    def round_robin(cells: list[pd.DataFrame], k: int) -> list:
        cells = [c.sample(frac=1, random_state=seed) for c in cells if len(c)]
        out, i = [], 0
        while len(out) < k and any(len(c) > i for c in cells):
            out += [c.iloc[i] for c in cells if len(c) > i][: k - len(out)]
            i += 1
        return out

    topics = [t for t in C.TOPIC_ORDER if t != "other"]
    fake = df[df.label == "fake"]
    gens = sorted(fake.generator.unique())
    fake_q = pd.DataFrame(round_robin([fake[(fake.topic == t) & (fake.generator == g)] for g in gens for t in topics],
                                      n_quick // 2))
    web = df[df.source.isin(["vript", "nexar"])]
    web_q = pd.DataFrame(round_robin([web[web.topic == t] for t in fake_q.topic.unique()], n_quick // 2))
    piq = df[df.source == "physics_iq"]
    both = piq.groupby(["pair_id", "perspective"]).filter(lambda d: d["take_num"].nunique() == 2)
    keys = pd.DataFrame(round_robin([both[both.topic == t].drop_duplicates(["pair_id", "perspective"])
                                     for t in ["gas", "falling_rigid"]], 2))
    piq_q = both.merge(keys[["pair_id", "perspective"]], on=["pair_id", "perspective"]) if len(keys) else both.iloc[:0]
    return pd.concat([piq_q, web_q, fake_q]).reset_index(drop=True)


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
                topic="unknown", group="single", pair_id=None)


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


# ----------------------------------------------------------------- notebook 05: unseen generators, blur-matched reals
EXTRA_MANIFEST = C.DATA / "manifest_05.csv"
UNSEEN_ROOT = C.RAW / "genvidbench" / "unseen" / "x"
NOT_SORA = ("Figure Status", "Sora | OpenAI")       # a robot demo and two compilation reels, not single Sora clips


def unseen_rows(n_kling_per_mode: int = 25, seed: int = C.SEED, rebuild: bool = False) -> list[dict]:
    """Sora and Kling clips from GenVidBench's 6.7m folder: generators no detector was trained on.

    They have no captions, so they get topic 'unknown'. Each clip is its own group.
    """
    rng = np.random.default_rng(seed)
    picks = [("sora", p) for p in sorted((UNSEEN_ROOT / "OpenAI_Sora").glob("*.mp4"))
             if not p.name.startswith(NOT_SORA)]
    for mode in ["I2V", "T2V"]:
        files = sorted((UNSEEN_ROOT / "keling" / mode).glob("*.mp4"))
        picks += [(f"kling_{mode.lower()}", files[i]) for i in sorted(rng.choice(len(files), min(n_kling_per_mode, len(files)), replace=False))]
    rows = []
    for gen, src in tqdm(picks, desc="normalise unseen"):
        cid = _clip_id("unseen", gen, src.name)
        dst = C.CLIPS / "unseen" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            normalise(src, dst)
        rows.append(_row(src, dst, clip_id=cid, label="fake", source="unseen", generator=gen,
                         scenario="web:" + src.stem, topic="unknown", caption=src.stem,
                         group=f"unseen:{cid}", pair_id=None))
    return rows


def blurmatch(src: Path, dst: Path, short_side: int) -> Path:
    """Down-scale a normalised clip to `short_side`, scale back to SHORT_SIDE, re-encode the same way.

    This copies what happens to a generator's 256-704 px output in the shared pipeline.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    s1 = f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)':flags=area"
    s2 = f"scale='if(gt(iw,ih),-2,{C.SHORT_SIDE})':'if(gt(iw,ih),{C.SHORT_SIDE},-2)':flags=bicubic"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", f"{s1},{s2},format=yuv420p",
                    "-c:v", C.CODEC, "-crf", str(C.CRF), "-preset", C.PRESET, "-an", str(dst)], check=True)
    return dst


def blurmatch_rows(df: pd.DataFrame, seed: int = C.SEED, rebuild: bool = False) -> list[dict]:
    """One degraded copy of every real clip, at a short side drawn from the fakes' native sizes.

    Clips already smaller than the draw (UCF-Crime, 240 px) are copied unchanged in size.
    The copy keeps the original's group, so grouped CV never splits a scene.
    """
    rng = np.random.default_rng(seed)
    fake_sides = sorted(df[df.label == "fake"][["native_w", "native_h"]].min(axis=1).astype(int).unique())
    rows = []
    for r in tqdm(df[df.label == "real"].itertuples(), total=int((df.label == "real").sum()), desc="blur-match"):
        native = int(min(r.native_w, r.native_h))
        s = min(int(rng.choice(fake_sides)), native)
        cid = "bm_" + r.clip_id
        dst = C.CLIPS / "blurmatch" / f"{cid}.mp4"
        if rebuild or not dst.exists():
            blurmatch(C.ROOT / r.path, dst, s)
        row = {k: getattr(r, k) for k in MANIFEST_COLUMNS}
        d = probe(dst)
        row.update(clip_id=cid, path=str(dst.relative_to(C.ROOT)), source=r.source + "+blurmatch",
                   native_w=s if r.native_w <= r.native_h else round(s * r.native_w / r.native_h),
                   native_h=s if r.native_h <= r.native_w else round(s * r.native_h / r.native_w),
                   n_frames=d["frames"], fps=round(d["fps"], 3), upscale=round(C.SHORT_SIDE / s, 3))
        rows.append(row)
    return rows


def build_extra_manifest(rebuild: bool = False) -> pd.DataFrame:
    """Manifest for notebook 05: unseen-generator fakes plus blur-matched copies of every real clip."""
    base = pd.read_csv(C.MANIFEST)
    df = pd.DataFrame(unseen_rows(rebuild=rebuild) + blurmatch_rows(base, rebuild=rebuild), columns=MANIFEST_COLUMNS)
    df.to_csv(EXTRA_MANIFEST, index=False)
    return df
