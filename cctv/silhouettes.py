"""Step 1b: the shape of every person found by detect.py, and how coarse it must be blurred. Slow, so cached."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from segment import Segmenter


def block_size(box):
    """Pixels that are averaged into one, so that a head is only 3 to 5 blocks wide: a person, but not who.
    Uses the width too: of somebody close to the camera only head and shoulders may be in the picture."""
    w, h = box[2] - box[0], box[3] - box[1]
    return int(np.clip(np.ceil(max(h / 28, w / 10, 4)), 4, 60))


def run(job):
    video, people, models, out = job
    if out.exists():
        return f"{out.name}: already done"
    cv2.setNumThreads(1)
    p = json.loads(people.read_text())
    boxes = {int(k): v for k, v in p["boxes"].items()}
    seg, cap, i, looks = Segmenter(models, 2), cv2.VideoCapture(str(video)), 0, {}
    while cap.grab():
        if boxes.get(i):
            img = cap.retrieve()[1]
            h, w = img.shape[:2]
            seg.look(img)
            coarse = np.zeros((h, w), np.uint8)
            for b, m in zip(boxes[i], seg.masks([b[:4] for b in boxes[i]])):
                x0, y0, x1, y1 = (int(v) for v in b[:4])
                inside = np.zeros((h, w), np.uint8)
                inside[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8] = 1
                m = cv2.dilate(m.astype(np.uint8) & inside, np.ones((7, 7), np.uint8))
                coarse = np.maximum(coarse, m * block_size(b))
            looks[str(i)] = coarse[::2, ::2]
        i += 1
    part = out.with_name("part_" + out.name)
    np.savez_compressed(part, **looks)
    part.rename(out)
    return f"{out.name}: {len(looks)} looks with people"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--models", default="data/models")
    ap.add_argument("--out", required=True, help="holds people_<camera>.json from detect.py")
    a = ap.parse_args()
    cams = json.loads(Path(a.site).read_text())["cameras"]
    jobs = [(Path(a.videos) / f"{c['id']}.mp4", Path(a.out) / f"people_{c['id']}.json", a.models,
             Path(a.out) / f"silhouettes_{c['id']}.npz") for c in cams]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)
