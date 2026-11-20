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
GVB_CAPTIONS = "GenVidBench/prompt_and_semantic_label/VidProM_13k_classes.txt"
# Whole words plus simple inflections (smoke/smoking/smoky, pour/pouring, splashes, flames).
KW_RE = {k: re.compile(rf"\b{k}(?:s|es|y|ing|ed)?\b", re.I) for k in C.KEYWORDS}
# Compounds where the keyword is not a fluid. Removed before matching.
NOT_FLUID = re.compile(r"\bfire\s*(?:hydrant|truck|engine|station|department|extinguisher|fighter|man|men)s?\b"
                       r"|\bfire(?:works?|place|fly|flies|fox|arm)\b", re.I)


def keywords_in(text: str) -> list[str]:
    text = NOT_FLUID.sub(" ", text)
    return [k for k, r in KW_RE.items() if r.search(text)]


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


def _caption_for(member: str, source: str, vidprom: dict[str, str]) -> str | None:
    stem = Path(member).stem
    if source == "vidprom":
        m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", stem)
        return vidprom.get(m.group(0)) if m else None
    if source == "filename" and "___" in stem:
        return stem.split("___", 1)[1].replace("_", " ")
    return None


def category_of(kws: list[str]) -> str:
    """gas beats liquid beats non_fluid when a caption has several ("fire" + "water" -> gas)."""
    if any(k in C.GAS_KEYWORDS for k in kws):
        return "gas"
    if any(k in C.LIQUID_KEYWORDS for k in kws):
        return "liquid"
    return "non_fluid"


def download_genvidbench(max_total: int = C.MAX_GENERATED) -> Path:
    """Download the small GenVidBench archives, keep caption-keyword matches, extract only those."""
    root = C.RAW / "genvidbench"
    vidprom = {}
    for ln in _hf_get(GVB_CAPTIONS).read_text(errors="ignore").splitlines():
        parts = ln.split("|||")
        if len(parts) == 4:
            vidprom[parts[1]] = html.unescape(parts[3])
    selection, report = [], []
    for repo_path, gen, source in GVB_ARCHIVES:
        archive = _hf_get(repo_path)
        listing = list_archive(archive)
        members = [m for m in listing if m.lower().endswith(".mp4")]
        inner_caps = {}
        if source == "none":
            # Look for a caption/prompt file inside the archive; extract only text files.
            txt = [m for m in listing if m.lower().endswith((".json", ".txt", ".csv", ".jsonl"))]
            if txt:
                extract(archive, root / gen / "_meta", txt)
            report.append(f"{gen}: {len(members)} mp4, {len(txt)} text files inside (captions: inspect {root / gen / '_meta'})")
        hits = []
        for m in members:
            cap = _caption_for(m, source, vidprom) or inner_caps.get(Path(m).stem)
            if not cap:
                continue
            kws = keywords_in(cap)
            if kws:
                hits.append((category_of(kws), m, cap, kws))
        # Deterministic pseudo-random order within a category (sorted by a hash of the name),
        # so the quota does not just take the alphabetically first uuids.
        import hashlib
        hits.sort(key=lambda h: hashlib.md5(h[1].encode()).hexdigest())
        take, counts = [], {}
        for h in hits:
            if counts.get(h[0], 0) < C.QUOTA[h[0]]:
                take.append(h)
                counts[h[0]] = counts.get(h[0], 0) + 1
        avail = {c: sum(h[0] == c for h in hits) for c in C.QUOTA}
        report.append(f"{gen}: {len(members)} mp4, hits per category {avail}, kept {counts}")
        if take:
            extract(archive, root / gen, [t[1] for t in take])
        for cat, m, cap, kws in take:
            selection.append({"generator": gen, "member": m, "path": str(root / gen / m), "category": cat,
                              "caption": cap, "keywords": ";".join(kws), "archive": repo_path})
    selection = selection[:max_total]
    (root / "selection.json").write_text(json.dumps(selection, indent=1))
    print("\n".join(report))
    print(f"GenVidBench: kept {len(selection)} clips -> {root / 'selection.json'}")
    return root


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        if what in ("physics_iq", "all"):
            download_physics_iq()
        if what in ("genvidbench", "all"):
            download_genvidbench()
    except DownloadError as e:
        print("\nMANUAL ACTION NEEDED:\n" + str(e), file=sys.stderr)
        sys.exit(2)
