"""Measures whether heads are really unrecognizable. Takes people found by check_privacy (Apple's detector, independent of
ours) in the ORIGINAL video and compares the fine detail in the upper part of each body before and after blurring.

  LIST=1 ./check_privacy original.mp4 | python check_blur.py original.mp4 blurred.mp4"""
import re
import sys

import cv2
import numpy as np


def detail(img, size):
    """Contrast of structures finer than `size` pixels."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.abs(g - cv2.GaussianBlur(g, (0, 0), size))


original, blurred = (cv2.VideoCapture(p) for p in sys.argv[1:3])
fps = [v.get(cv2.CAP_PROP_FPS) for v in (original, blurred)]
W, H = (int(original.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
background = cv2.resize(cv2.imread(sys.argv[2].replace(".mp4", ".jpg")), (W, H))
ratios, worst = [], []
for line in sys.stdin:
    m = re.search(r"t=([\d.]+) x=([-\d.]+) y=([-\d.]+) w=([\d.]+) h=([\d.]+) conf", line)
    if not m:
        continue
    t, x, y, w, h = map(float, m.groups())
    frames = []
    for v, f in zip((original, blurred), fps):
        v.set(cv2.CAP_PROP_POS_FRAMES, round(t * f))
        ok, img = v.read()
        frames.append(cv2.resize(img, (W, H)) if ok else None)
    if any(f is None for f in frames):
        continue
    x0, x1 = int(max(0, x) * W), int(min(1, x + w) * W)
    y0, y1 = int(max(0, y) * H), int(min(1, y + 0.3 * h) * H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        continue
    a, b, bg = (f[y0:y1, x0:x1] for f in (*frames, background))
    person = cv2.absdiff(a, bg).max(2) > 40  # the rest of the box is background, which stays sharp
    if person.sum() < 60:
        continue
    size = max(2.0, h * H / 40)
    r = detail(b, size)[person].mean() / detail(a, size)[person].mean()
    ratios.append(r)
    worst.append((round(float(r), 2), t, x0, y0))
r = np.array(ratios)
print(f"{sys.argv[2].split('/')[-1]}: {len(r)} heads, fine detail left: median {100 * np.median(r):.0f}%, "
      f"over 60% left in {(r > 0.6).sum()}; most: {sorted(worst, reverse=True)[:4]}")
