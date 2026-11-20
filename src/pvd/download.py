"""Downloaders for Physics-IQ (real) and GenVidBench (generated).

Rule: if a download fails or needs manual auth, raise DownloadError with the exact
manual step. Never substitute other data silently.

Run from the command line:
    python -u -m pvd.download physics_iq
    python -u -m pvd.download genvidbench
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from . import config as C

GCS_API = "https://storage.googleapis.com/storage/v1/b/physics-iq-benchmark/o"
GCS_DL = "https://storage.googleapis.com/physics-iq-benchmark/"
GVB_REPO = "jian-0/GenVidBench"

# Physics-IQ file names look like
# 0139_testing-videos_16FPS_perspective-left_take-1_trimmed-paper-smoke.mp4
PIQ_RE = re.compile(
    r"(?P<id>\d{4})_(?P<kind>[a-z-]+)_(?P<fps>\w+?)_perspective-(?P<persp>left|center|right)"
    r"(?:_take-(?P<take>\d))?_trimmed-(?P<scenario>[a-z0-9-]+)\.(?:mp4|jpg)"
)
N_PIQ_SCENES = 198   # take-2 id = take-1 id + 198


class DownloadError(RuntimeError):
    """A download needs a human. The message says what to do."""


@dataclass
class PiqFile:
    name: str
    size: int
    id: int
    persp: str
    take: int | None
    scenario: str


def parse_piq_name(name: str) -> dict | None:
    m = PIQ_RE.search(Path(name).name)
    if not m:
        return None
    d = m.groupdict()
    return {"id": int(d["id"]), "perspective": d["persp"],
            "take": int(d["take"]) if d["take"] else None, "scenario": d["scenario"]}


def _gcs_list(prefix: str) -> list[tuple[str, int]]:
    out, token = [], None
    while True:
        q = {"prefix": prefix, "maxResults": "1000", "fields": "items(name,size),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = GCS_API + "?" + urllib.parse.urlencode(q)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
        except Exception as e:  # noqa: BLE001
            raise DownloadError(
                f"Could not list the public Physics-IQ bucket ({e}).\n"
                "Manual route: request access to the HF dataset "
                "'Anates-Labs-Research/Physics-IQ-Verified' (auto-approved), run `hf auth login`, then\n"
                "  hf download Anates-Labs-Research/Physics-IQ-Verified --repo-type dataset "
                f"--include 'split-videos/testing/16FPS/*' --local-dir {C.RAW / 'physics_iq'}"
            ) from e
        out += [(i["name"], int(i["size"])) for i in d.get("items", []) if not i["name"].endswith("/")]
        token = d.get("nextPageToken")
        if not token:
            return out


def _fetch(url: str, dest: Path, size: int | None = None) -> Path:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    if size is not None and dest.stat().st_size != size:
        raise DownloadError(f"Size mismatch for {dest.name}: got {dest.stat().st_size}, expected {size}.")
    return dest


def download_physics_iq(scenarios: list[str] | None = None, fps: str = "16FPS") -> Path:
    """Testing clips (both takes), switch frames and motion masks.

    Fluid/thermo scenes: all three perspectives. Every other scene (solid mechanics, optics,
    magnetism): the perspectives in C.NON_FLUID_PERSPECTIVES only, as a control stratum.
    The testing split is the 5 s after the switch frame. That is what an image-to-video
    model continues from, so it is the correct real counterpart of a matched fake.
    """
    scenarios = scenarios or C.FLUID_SCENARIOS
    root = C.RAW / "physics_iq"
    wanted = []
    for prefix in (f"split-videos/testing/{fps}/", "switch-frames/", f"video-masks/real/{fps}/"):
        for name, size in _gcs_list(prefix):
            p = parse_piq_name(name)
            if p and (p["scenario"] in scenarios or p["perspective"] in C.NON_FLUID_PERSPECTIVES):
                wanted.append((name, size))
    if not wanted:
        raise DownloadError("Physics-IQ listing returned no fluid files; the bucket layout may have changed.")
    total = sum(s for _, s in wanted)
    print(f"Physics-IQ: {len(wanted)} files, {total / 1e9:.2f} GB -> {root}")
    for name, size in tqdm(wanted, desc="physics-iq"):
        _fetch(GCS_DL + urllib.parse.quote(name), root / name, size)
    return root


# ----------------------------------------------------------------- GenVidBench
# Each archive: (repo path, generator label, caption source)
#   "vidprom": file name holds a VidProM uuid -> caption in VidProM_13k_classes.txt
#   "filename": caption is in the file name ("00001___a truck driving.mp4")
#   "none": no caption shipped; clips are kept only if a caption file is found inside the archive
GVB_ARCHIVES = [
    ("GenVidBench/Pair1/ms.rar", "modelscope_t2v", "vidprom"),
    ("GenVidBench/Pair2/cogvideo.rar", "cogvideo", "filename"),
    ("GenVidBench/Pair2/svd.rar", "svd", "filename"),
    ("GenVidBench/6.7m/OpenAI_Sora.zip", "sora", "none"),
    ("GenVidBench/6.7m/keling.zip", "kling", "none"),
]
GVB_LABELS = {  # semantic-label files: id|||video id|||object_action_location|||caption
    "vidprom": "GenVidBench/prompt_and_semantic_label/VidProM_13k_classes.txt",
    "hdvg": "GenVidBench/prompt_and_semantic_label/HDVG_14k_classes.txt",
    "vript": "GenVidBench/prompt_and_semantic_label/Vript_20k_classes.txt",
}
TOPIC_RX = {t: re.compile(d["rx"], re.I) for t, d in C.TOPICS.items() if d["rx"]}
NOT_TOPIC = re.compile(C.NOT_TOPIC, re.I)
WAVE_CRASH = re.compile(C.WAVE_CRASH, re.I)


def topic_of(caption: str, object_label: str | None = None) -> tuple[str, list[str]]:
    """First topic (in C.TOPIC_ORDER) whose regex matches the caption or whose semantic object
    label matches. Returns (topic, matched words). 'other' if nothing matches."""
    text = NOT_TOPIC.sub(" ", WAVE_CRASH.sub(" waves ", caption or ""))
    for t in C.TOPIC_ORDER:
        d = C.TOPICS[t]
        if d["rx"]:
            hits = sorted({m.group(0).lower() for m in TOPIC_RX[t].finditer(text)})
            if hits:
                return t, hits
        if object_label and d.get("label") == object_label:
            return t, [f"label:{object_label}"]
    return "other", []


def keywords_in(text: str) -> list[str]:
    """Matched topic words of a free-text name (used for single clips)."""
    return topic_of(text)[1]


def load_labels(kind: str) -> dict[str, dict]:
    """video id -> {caption, object}. For HDVG the key is also the 5-digit row index, because
    CogVideo/SVD file names carry the index ('00001___a truck driving ...')."""
    out = {}
    for ln in _hf_get(GVB_LABELS[kind]).read_text(errors="ignore").splitlines():
        parts = ln.split("|||")
        if len(parts) != 4:
            continue
        idx, vid, lab, cap = parts
        obj = C.OBJECT_LABELS.get(int(lab.split("_")[0]), "Others") if lab.split("_")[0].isdigit() else None
        rec = {"caption": html.unescape(cap), "object": obj, "video_id": vid}
        out[vid] = rec
        out[idx] = rec
    return out


def _hf_get(path: str) -> Path:
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(GVB_REPO, path, repo_type="dataset",
                                    local_dir=C.RAW / "genvidbench"))
    except Exception as e:  # noqa: BLE001
        raise DownloadError(
            f"GenVidBench download of {path} failed: {e}\n"
            "Manual route: open https://huggingface.co/datasets/jian-0/GenVidBench, accept any terms, "
            "run `hf auth login`, then rerun `python -m pvd.download genvidbench`."
        ) from e


def _bsdtar() -> str:
    """libarchive's bsdtar reads RAR4/RAR5 and zip. Homebrew p7zip 17.05 fails on RAR method m3
    ("Unsupported Method") for part of GenVidBench's ms.rar, so it is not used."""
    exe = shutil.which("bsdtar")
    if not exe:
        raise DownloadError("bsdtar (libarchive) is needed to read .rar archives. macOS ships it; "
                            "on Linux: `apt install libarchive-tools`.")
    return exe


def list_archive(archive: Path) -> list[str]:
    out = subprocess.run([_bsdtar(), "-tf", str(archive)], capture_output=True, text=True, check=True).stdout
    return [ln for ln in out.splitlines() if ln and not ln.endswith("/")]


def extract(archive: Path, dest: Path, members: list[str]) -> None:
    """Extract only `members` (in chunks, to keep the command line short)."""
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(members), 200):
        subprocess.run([_bsdtar(), "-xf", str(archive), "-C", str(dest), *members[i:i + 200]],
                       capture_output=True, check=True)


UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _label_for(member: str, source: str, labels: dict[str, dict]) -> dict | None:
    stem = Path(member).stem
    if source == "vidprom":
        m = UUID_RE.search(stem)
        return labels.get(m.group(0)) if m else None
    if source == "hdvg" and "___" in stem:
        rec = labels.get(stem.split("___", 1)[0])
        return rec or {"caption": stem.split("___", 1)[1].replace("_", " "), "object": None}
    return None


def _hashed(items, key):
    import hashlib
    return sorted(items, key=lambda h: hashlib.md5(key(h).encode()).hexdigest())


def select_by_topic(cands: list[dict], quota: int) -> list[dict]:
    """Up to `quota` candidates per topic, in a deterministic pseudo-random order."""
    out, counts = [], {}
    for c in _hashed(cands, lambda c: c["member"]):
        if counts.get(c["topic"], 0) < quota:
            out.append(c)
            counts[c["topic"]] = counts.get(c["topic"], 0) + 1
    return out


GVB_ARCHIVES = [  # (repo path, generator, label source)
    ("GenVidBench/Pair1/ms.rar", "modelscope_t2v", "vidprom"),
    ("GenVidBench/Pair2/cogvideo.rar", "cogvideo", "hdvg"),
    ("GenVidBench/Pair2/svd.rar", "svd", "hdvg"),
]


def download_genvidbench(quota: int = C.QUOTA_FAKE) -> Path:
    """Download the GenVidBench fake archives, assign a topic to every clip from its caption and
    semantic label, keep `quota` per (generator, topic), and extract only those."""
    root = C.RAW / "genvidbench"
    labels = {k: load_labels(k) for k in ("vidprom", "hdvg")}
    selection = []
    for repo_path, gen, source in GVB_ARCHIVES:
        archive = _hf_get(repo_path)
        cands = []
        for m in list_archive(archive):
            if not m.lower().endswith(".mp4"):
                continue
            rec = _label_for(m, source, labels[source])
            if rec:
                t, words = topic_of(rec["caption"], rec["object"])
                cands.append({"member": m, "topic": t, "keywords": ";".join(words), "caption": rec["caption"],
                              "object": rec["object"]})
        take = select_by_topic(cands, quota)
        avail = {t: sum(c["topic"] == t for c in cands) for t in C.TOPIC_ORDER}
        print(f"{gen}: {len(cands)} labelled clips, per topic {avail}, kept {len(take)}")
        extract(archive, root / gen, [c["member"] for c in take])
        for c in take:
            selection.append(c | {"generator": gen, "path": str(root / gen / c["member"]), "archive": repo_path})
    (root / "selection.json").write_text(json.dumps(selection, indent=1))
    print(f"GenVidBench: kept {len(selection)} clips -> {root / 'selection.json'}")
    return root


def select_vript(quota: int = C.QUOTA_REAL_WEB) -> Path:
    """Topic-matched real web clips from the streamed Vript prefix (see stream_vript)."""
    root = C.RAW / "vript"
    labels = load_labels("vript")
    cands = []
    for p in sorted(root.rglob("*.mp4")):
        rec = labels.get(p.stem)
        if rec is None or p.stat().st_size < 10_000:
            continue
        t, words = topic_of(rec["caption"], rec["object"])
        cands.append({"member": p.stem, "path": str(p), "topic": t, "keywords": ";".join(words),
                      "caption": rec["caption"], "object": rec["object"],
                      "youtube_id": p.stem.rsplit("-Scene-", 1)[0]})
    # The 10 GB Vript prefix holds no real crash: its only 2 crash-word captions are a gopher and an
    # unfocused close-up (read 2026-11-20). Real crashes come from Nexar dashcam clips instead.
    cands = [c for c in cands if c["topic"] != "crash"]
    take = select_by_topic(cands, quota)
    avail = {t: sum(c["topic"] == t for c in cands) for t in C.TOPIC_ORDER}
    print(f"vript: {len(cands)} labelled clips on disk, per topic {avail}, kept {len(take)}")
    (root / "selection.json").write_text(json.dumps(take, indent=1))
    return root


# ----------------------------------------------------------------- Vript (real web clips)
VRIPT_URL = "https://huggingface.co/datasets/jian-0/GenVidBench/resolve/main/GenVidBench/Pair1/vript.rar"
VRIPT_CAPTIONS = "GenVidBench/prompt_and_semantic_label/Vript_20k_classes.txt"


def stream_vript(max_gb: float = 10.0) -> Path:
    """Stream the first `max_gb` of the 49 GB Vript real-clip archive through bsdtar.

    RAR stores each member's header inline, so a prefix of the archive is a valid archive of
    its first members; only the last, cut-off member is lost. Members are ordered by YouTube
    id, which is unrelated to content, so the prefix is a content-random sample (~1.5 MB/clip
    measured on the first 300 MB: 203 clips).
    """
    import requests
    dest = C.RAW / "vript"
    dest.mkdir(parents=True, exist_ok=True)
    _hf_get(VRIPT_CAPTIONS)
    limit = int(max_gb * 1e9)
    proc = subprocess.Popen([_bsdtar(), "-xf", "-", "-C", str(dest)], stdin=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    sent = 0
    try:
        with requests.get(VRIPT_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 22):
                proc.stdin.write(chunk)
                sent += len(chunk)
                if sent // (1 << 30) != (sent - len(chunk)) // (1 << 30):
                    print(f"vript: {sent / 1e9:.1f} GB streamed", flush=True)
                if sent >= limit:
                    break
    except Exception as e:  # noqa: BLE001
        raise DownloadError(f"Vript stream failed after {sent / 1e9:.2f} GB: {e}") from e
    finally:
        proc.stdin.close()
        proc.wait()
    n = len(list(dest.rglob("*.mp4")))
    print(f"vript: {sent / 1e9:.2f} GB streamed, {n} clips on disk (the last, truncated one may be broken)")
    return dest


# ----------------------------------------------------------------- Nexar (real dashcam collisions)
NEXAR_REPO = "akhil0790/nexar_collision_prediction"   # ungated mirror of nexar-ai/nexar_collision_prediction
NEXAR_CITATION = ('Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, '
                  "https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction.")


def download_nexar(n: int = 30) -> Path:
    """Real dashcam collisions / near-misses with annotated event time (Nexar Open Data License:
    research use with attribution; it forbids using the data to CREATE manipulated media, so these
    clips are only ever a real reference, never conditioning frames for fakes).

    Picks `n` training positives in a deterministic pseudo-random order and writes selection.json
    with the event time; the 5 s window around the event is cut at normalisation.
    """
    import hashlib
    import pandas as pd
    from huggingface_hub import hf_hub_download
    root = C.RAW / "nexar"
    try:
        meta = pd.read_csv(hf_hub_download(NEXAR_REPO, "train/positive/metadata.csv", repo_type="dataset", local_dir=root))
        meta = meta.iloc[sorted(range(len(meta)), key=lambda i: hashlib.md5(meta.file_name[i].encode()).hexdigest())][:n]
        sel = []
        for _, r in tqdm(meta.iterrows(), total=len(meta), desc="nexar"):
            p = hf_hub_download(NEXAR_REPO, f"train/positive/{r.file_name}", repo_type="dataset", local_dir=root)
            sel.append({"path": p, "member": r.file_name, "time_of_event": float(r.time_of_event),
                        "caption": f"dashcam collision or near-miss ({r.scene}, {r.weather}, {r.light_conditions} light)"})
    except Exception as e:  # noqa: BLE001
        raise DownloadError(f"Nexar download failed: {e}\nManual route: https://huggingface.co/datasets/nexar-ai/"
                            "nexar_collision_prediction (accept terms, `hf auth login`), then set NEXAR_REPO.") from e
    (root / "selection.json").write_text(json.dumps(sel, indent=1))
    print(f"nexar: {len(sel)} positive clips -> {root / 'selection.json'}")
    return root


# ----------------------------------------------------------------- UCF-Crime (real CCTV, 320x240, 30 fps)
UCF_BASE = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/"
UCF_PARTS = {"Arson": "Anomaly-Videos-Part-1.zip", "Explosion": "Anomaly-Videos-Part-2.zip",
             "RoadAccidents": "Anomaly-Videos-Part-3.zip"}
UCF_TOPIC = {"RoadAccidents": "crash", "Explosion": "crash", "Arson": "gas", "Normal": "other"}
UCF_CITATION = "Sultani, Chen, Shah. Real-world Anomaly Detection in Surveillance Videos. CVPR 2018."


def download_ucf(n_normal: int = 30) -> Path:
    """Original UCF-Crime videos (30 fps) fetched member by member over HTTP ranges.

    Only test videos with a temporal event annotation are taken (RoadAccidents, Explosion, Arson),
    so the 5 s window can be cut around the real event; plus `n_normal` everyday CCTV videos.
    Research use only; cite UCF_CITATION. (The Kaggle 'limited' copy is ~1 fps and unusable here.)
    """
    import hashlib
    from .remotezip import open_remote_zip
    root = C.RAW / "ucf_crime"
    root.mkdir(parents=True, exist_ok=True)
    ann_path = root / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    if not ann_path.exists():
        _fetch(UCF_BASE + "UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt", ann_path)
    events = {}
    for ln in ann_path.read_text().splitlines():
        f = ln.split()
        if len(f) >= 4 and f[1] in UCF_PARTS:
            events[f[0]] = {"cls": f[1], "start": int(f[2]), "end": int(f[3])}
    sel = []
    try:
        for cls, part in UCF_PARTS.items():
            z, _ = open_remote_zip(UCF_BASE + part)
            members = {Path(i.filename).name: i for i in z.infolist() if i.filename.endswith(".mp4")}
            for name, ev in tqdm([(n, e) for n, e in events.items() if e["cls"] == cls], desc=f"ucf {cls}"):
                if name not in members:
                    continue
                dst = root / cls / name
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(members[name]) as src, open(dst, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
                sel.append({"path": str(dst), "member": name, "cls": cls, "topic": UCF_TOPIC[cls],
                            "event_start_frame": ev["start"], "event_end_frame": ev["end"],
                            "caption": f"CCTV {cls} (UCF-Crime), annotated event frames {ev['start']}-{ev['end']}"})
        z, _ = open_remote_zip(UCF_BASE + "Normal_Videos_for_Event_Recognition.zip")
        normals = sorted([i for i in z.infolist() if i.filename.endswith(".mp4")],
                         key=lambda i: hashlib.md5(i.filename.encode()).hexdigest())[:n_normal]
        for info in tqdm(normals, desc="ucf normal"):
            name = Path(info.filename).name
            dst = root / "Normal" / name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            sel.append({"path": str(dst), "member": name, "cls": "Normal", "topic": "other",
                        "event_start_frame": None, "event_end_frame": None,
                        "caption": "CCTV everyday scene (UCF-Crime normal video)"})
    except Exception as e:  # noqa: BLE001
        raise DownloadError(f"UCF-Crime range download failed: {e}\nManual route: "
                            "https://www.crcv.ucf.edu/projects/real-world/ (full archive).") from e
    (root / "selection.json").write_text(json.dumps(sel, indent=1))
    print(f"ucf: {len(sel)} videos -> {root / 'selection.json'}")
    return root


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        if what in ("physics_iq", "all"):
            download_physics_iq()
        if what in ("genvidbench", "all"):
            download_genvidbench()
        if what in ("nexar", "all"):
            download_nexar()
        if what in ("ucf", "all"):
            download_ucf()
        if what in ("vript", "all"):
            stream_vript(C.VRIPT_GB)
            select_vript()
    except DownloadError as e:
        print("\nMANUAL ACTION NEEDED:\n" + str(e), file=sys.stderr)
        sys.exit(2)
