"""Matched image-to-video fakes: Stable Video Diffusion XT continues each Physics-IQ switch frame.

The real continuation of the same frame is the Physics-IQ take-1 clip, so every fake has a real twin
with the same scene, camera, objects and start state. Only the motion after the first frame differs.
This removes the content, camera and source confounds of the GenVidBench comparison in one step.

    python scripts/generate_svd_matched.py              # pilot: 12 scenes (see PILOT)
    python scripts/generate_svd_matched.py --all        # all 66 center-camera scenes

Output: data/generated_matched/svd_xt/<4-digit id>_svd_xt.mp4, picked up by data.build_manifest().
Resumable: a scene whose MP4 exists is skipped. Each clip's settings and time go to a JSON log.

Settings (fixed before seeing any result):
* stabilityai/stable-video-diffusion-img2vid-xt (not gated; Stability AI community licence), fp16.
* 1024x576 input (SVD's native size; the 3840x2160 switch frame is resized, same 16:9 aspect).
* 25 frames saved at 8 fps (3.1 s): 8 fps is the common view's frame rate, so no decimation.
* fps conditioning 8, motion_bucket_id 127 (SVD default), noise_aug_strength 0.02, seed 0 per scene.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data" / "raw" / "physics_iq" / "switch-frames"
OUT = ROOT / "data" / "generated_matched" / "svd_xt"
LOG = OUT / "generation_log.json"
MODEL = "stabilityai/stable-video-diffusion-img2vid-xt"
# Pilot: 12 center-camera scenes spread over topics (6 falling/rigid, 3 liquid, 2 gas, 1 other),
# the first ones by Physics-IQ id within each topic of the manifest.
PILOT_PER_TOPIC = {"falling_rigid": 6, "liquid": 3, "gas": 2, "other": 1}
N_FRAMES, FPS, MOTION, NOISE_AUG, SIZE = 25, 8, 127, 0.02, (1024, 576)


def scenes(all_scenes: bool) -> list[tuple[int, Path]]:
    import pandas as pd
    files = {int(re.match(r"(\d{4})_", p.name).group(1)): p for p in FRAMES.glob("*perspective-center*.jpg")}
    if all_scenes:
        return sorted(files.items())
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    piq = man[(man.source == "physics_iq") & (man.perspective == "center") & (man.take_num == 1)]
    ids = []
    for topic, k in PILOT_PER_TOPIC.items():
        ids += sorted(piq[piq.topic == topic].scenario_id.astype(int))[:k]
    return [(i, files[i]) for i in ids if i in files]


def main(all_scenes: bool) -> None:
    from diffusers import StableVideoDiffusionPipeline
    from diffusers.utils import export_to_video, load_image
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    log = json.loads(LOG.read_text()) if LOG.exists() else {}
    todo = [(i, p) for i, p in scenes(all_scenes) if not (OUT / f"{i:04d}_svd_xt.mp4").exists()]
    print(f"device {dev}; {len(todo)} scenes to generate, {len(log)} already logged", flush=True)
    if not todo:
        return
    pipe = StableVideoDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16")
    if dev == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(dev)
    for i, p in todo:
        t = time.time()
        img = load_image(str(p)).resize(SIZE)
        g = torch.Generator("cpu").manual_seed(0)
        frames = pipe(img, num_frames=N_FRAMES, fps=FPS, motion_bucket_id=MOTION, noise_aug_strength=NOISE_AUG,
                      decode_chunk_size=4, generator=g).frames[0]
        dst = OUT / f"{i:04d}_svd_xt.mp4"
        export_to_video(frames, str(dst), fps=FPS)
        log[f"{i:04d}"] = {"switch_frame": p.name, "model": MODEL, "frames": N_FRAMES, "fps": FPS, "motion_bucket_id": MOTION,
                           "noise_aug_strength": NOISE_AUG, "seed": 0, "size": SIZE, "device": dev, "seconds": round(time.time() - t, 1)}
        LOG.write_text(json.dumps(log, indent=1))
        print(f"{i:04d} {p.name[:60]} {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 66 center-camera scenes instead of the 12-scene pilot")
    main(ap.parse_args().all)
