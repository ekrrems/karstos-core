"""Step 1a: find people in every camera of a site, five times per second. Slow, so the result is cached."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from people import PeopleDetector

RATE = 5  # looks per second


def run(job):
    video, model, out, threads = job
    if out.exists():
        return f"{out.name}: already done"
    det = PeopleDetector(model, threads)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / RATE))
    boxes, i = {}, 0
    while cap.grab():
        if i % step == 0:
            boxes[i] = [[round(float(v), 2) for v in b] for b in det(cap.retrieve()[1])]
        i += 1
    if not boxes:
        raise RuntimeError(f"cannot read {video}")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    part.write_text(json.dumps({"fps": fps, "frames": i, "step": step, "boxes": boxes}))
    part.rename(out)
    return f"{out.name}: {len(boxes)} looks, {sum(map(len, boxes.values()))} boxes"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--videos", required=True, help="folder with <camera id>.mp4")
    ap.add_argument("--model", default="data/models/yolox_m.onnx")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cams = json.loads(Path(a.site).read_text())["cameras"]
    jobs = [(Path(a.videos) / f"{c['id']}.mp4", a.model, Path(a.out) / f"people_{c['id']}.json", 2) for c in cams]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)
