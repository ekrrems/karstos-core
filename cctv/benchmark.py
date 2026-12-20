"""How long does each step take for one camera picture on this computer? Run it with nothing else going on.
   build/vision-venv/bin/python cctv/benchmark.py --site cctv/sites/warehouse_026.json --videos data/smartspaces/Warehouse_026/videos --out out/cctv/warehouse_026"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from depth import relative_depth
from occupancy import OccupancyJudge
from people import PeopleDetector
from process import MOVER, blur, moving
from segment import Segmenter

ap = argparse.ArgumentParser()
ap.add_argument("--site", required=True)
ap.add_argument("--videos", required=True)
ap.add_argument("--models", default="data/models")
ap.add_argument("--out", required=True, help="results of an earlier run, for the pictures without people")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
cams = json.loads(Path(a.site).read_text())["cameras"]
times = {}


def clock(name, f, *args):
    t = time.perf_counter()
    r = f(*args)
    times.setdefault(name, []).append(1000 * (time.perf_counter() - t))
    return r


find, seg, judge = PeopleDetector(f"{a.models}/yolox_m.onnx", a.threads), Segmenter(a.models, a.threads), OccupancyJudge(a.models, a.threads)
for warm in (True, False):
    times.clear()
    for n, c in enumerate(cams, 1):
        clean = cv2.imread(f"{a.out}/camera_{n}.jpg")
        soft = cv2.GaussianBlur(clean, (0, 0), 2)
        cap, i = cv2.VideoCapture(f"{a.videos}/{c['id']}.mp4"), 0
        while cap.grab():
            i += 1
            if i % 30 or not 1000 < i <= (1060 if warm else 1400):  # the part with people and the forklift
                continue
            img = clock("read the picture", lambda: cap.retrieve()[1])
            clock("find people, whole picture only", find._run, img)
            boxes = clock("find people, whole picture and 6 enlarged parts", find, img)
            if len(boxes):
                clock("SAM: take in the picture", seg.look, img)
                clock("SAM: cut out everybody found", seg.masks, [b[:4] for b in boxes])
            clock("blur", lambda: blur(img, moving(img, soft) * MOVER))
        for l in c["locations"][:4 if warm else None]:
            clock("CLIP: full or empty, one location", judge.score, clean, l["outline"], l["kind"])
print(f"{a.threads} threads, processor only\n{'step':50}{'median':>9}{'slowest':>9}")
for k, v in times.items():
    print(f"{k:50}{np.median(v):6.0f} ms{max(v):6.0f} ms   ({len(v)} times)")
med = {k: np.median(v) for k, v in times.items()}
look = sum(v for k, v in med.items() if "whole picture only" not in k and "CLIP" not in k)
print(f"one look at one camera with people in it: {look:.0f} ms, {1000 / look:.1f} per second")
