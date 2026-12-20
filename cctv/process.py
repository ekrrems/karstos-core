"""Step 2: people-free still images, blurred videos, outlines of the goods and the status of every location."""
import argparse
import json
import os
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from occupancy import OccupancyJudge, status
from segment import Segmenter

VIDEO_FPS = 10
HIDDEN_LIMIT = 0.3   # a location counts as hidden in a frame when this much of it is covered
MOVER = 10           # blur for things that move but were not recognized as people, px per block
ZONE = 40            # blur for privacy zones and for spots never seen without a person
CHANGE_LIMIT = 0.25  # share of a location that must look different between start and end of the video


def grow(box, share, w, h):
    x0, y0, x1, y1 = box[:4]
    dx, dy = share * (x1 - x0) + 6, share * (y1 - y0) + 6
    return max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(w, int(x1 + dx)), min(h, int(y1 + dy))


class Camera:
    def __init__(self, cam, video, people, silhouettes):
        self.cam, self.video = cam, str(video)
        p = json.loads(people.read_text())
        self.fps, self.frames, self.step = p["fps"], p["frames"], p["step"]
        self.boxes = {int(k): v for k, v in p["boxes"].items()}
        with np.load(silhouettes) as z:
            self.shapes = {int(k): z[k] for k in z.files}

    def silhouettes(self, i, w, h):
        """Blur strength per pixel for people at frame i. Between two looks: both shapes together."""
        k = i // self.step * self.step
        s = np.zeros((h, w), np.uint8)
        for j in {k, k + self.step} if i % self.step else {k}:
            if j in self.shapes:
                s = np.maximum(s, cv2.resize(self.shapes[j], (w, h), interpolation=cv2.INTER_NEAREST))
        return s

    def people_mask(self, i, shape, share):
        """People at frame i, taken from the looks just before and after so nobody slips through in between."""
        m = np.zeros(shape[:2], np.uint8)
        k = i // self.step * self.step
        for j in (k - self.step, k, k + self.step, k + 2 * self.step):
            for b in self.boxes.get(j, []):
                x0, y0, x1, y1 = grow(b, share, shape[1], shape[0])
                m[y0:y1, x0:x1] = 255
        return m

    def zones(self, m):
        for z in self.cam.get("privacy_zones", []):
            cv2.fillPoly(m, [np.array(z)], 255)
        return m

    def read(self, every):
        cap, i = cv2.VideoCapture(self.video), 0
        while cap.grab():
            if i % every == 0:
                yield i, cap.retrieve()[1]
            i += 1

    def clean_images(self):
        """Median of the pixels without people: for the whole video, its first third and its last third."""
        frames, masks, at = [], [], []
        for i, f in self.read(20):
            frames.append(f)
            masks.append(self.zones(self.people_mask(i, f.shape, 0.15)) > 0)
            at.append(i / self.frames)
        frames, masks, at = np.stack(frames), np.stack(masks), np.array(at)
        out = []
        for part in (at >= 0, at < 1 / 3, at >= 2 / 3):
            f, m = frames[part], masks[part]
            img = np.zeros(f.shape[1:], np.uint8)
            for y in range(0, f.shape[1], 90):
                v = f[:, y:y + 90].astype(np.float32)
                v[m[:, y:y + 90]] = np.nan
                with warnings.catch_warnings():  # pixels always covered by a person stay grey and get blurred
                    warnings.simplefilter("ignore", RuntimeWarning)
                    img[y:y + 90] = np.nan_to_num(np.nanmedian(v, 0), nan=127).astype(np.uint8)
            out.append((img, (~m).sum(0) >= 3))  # second: pixels seen often enough without people
        return out


def blur(img, coarse):
    """coarse: size in pixels of the blocks that are averaged into one value, 0 = leave as it is.
    Averaging throws the detail away for good; smoothing afterwards only makes it look better."""
    h, w = img.shape[:2]
    out = img.copy()
    for c in np.unique(coarse).tolist():
        if c == 0:
            continue
        m = (coarse == c).astype(np.uint8)
        x, y, bw, bh = cv2.boundingRect(m)
        x0, y0, x1, y1 = max(0, x - 2 * c), max(0, y - 2 * c), min(w, x + bw + 2 * c), min(h, y + bh + 2 * c)
        part = img[y0:y1, x0:x1]
        n = (max(1, (x1 - x0) // int(c)), max(1, (y1 - y0) // int(c)))
        soft = cv2.resize(cv2.resize(part, n, interpolation=cv2.INTER_AREA), part.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        soft = cv2.GaussianBlur(soft, (0, 0), c / 3)
        inside = m[y0:y1, x0:x1] > 0
        out[y0:y1, x0:x1][inside] = soft[inside]
    return out


def moving(img, clean):
    """Anything that differs from the clean image. Catches people the detector misses, e.g. behind racks."""
    d = cv2.absdiff(cv2.GaussianBlur(img, (0, 0), 2), clean).max(2)
    m = cv2.morphologyEx((d > 24).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 80
    return cv2.dilate(keep[label], np.ones((9, 9), np.uint8))


def goods_outline(seg, outline, w, h):
    """The goods inside a hand-drawn outline: mask, and its border as polygons for the page."""
    p = np.array(outline, np.float32)
    mid = p.mean(0)
    m = seg.masks([np.r_[p.min(0), p.max(0)]], np.vstack([mid, mid + 0.45 * (p - mid)]))[0].astype(np.uint8)
    near = np.zeros((h, w), np.uint8)
    cv2.fillPoly(near, [p.astype(int)], 1)
    m &= cv2.dilate(near, np.ones((51, 51), np.uint8))
    round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, round_), cv2.MORPH_OPEN, round_)
    borders, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    borders = [c for c in borders if cv2.contourArea(c) > 0.06 * m.sum()]
    m[:] = 0
    cv2.fillPoly(m, borders, 1)  # also closes holes
    return m, [cv2.approxPolyDP(c, 1.5, True)[:, 0].tolist() for c in borders]


def process(job):
    cam, number, video, people, silhouettes, models, out = job
    cv2.setNumThreads(2)
    c = Camera(cam, video, people, silhouettes)
    (clean, seen), (first, seen1), (last, seen3) = c.clean_images()
    soft_clean = cv2.GaussianBlur(clean, (0, 0), 2)
    unseen = cv2.dilate((~seen).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
    still = blur(clean, np.where(c.zones(unseen) > 0, ZONE, 0).astype(np.uint8))
    cv2.imwrite(str(out / f"camera_{number}.jpg"), still, [cv2.IMWRITE_JPEG_QUALITY, 90])

    h, w = clean.shape[:2]
    areas = {}
    for l in cam["locations"]:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(l["outline"])], 1)
        areas[l["id"]] = m > 0
    hidden = {k: 0 for k in areas}
    zone = c.zones(np.zeros((h, w), np.uint8))
    every = max(1, round(c.fps / VIDEO_FPS))
    target = out / f"camera_{number}.mp4"
    part = target.with_suffix(f".{os.getpid()}.part.mp4")  # own name: an interrupted run may still be writing
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
         f"{c.fps / every:g}", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-threads", "2", "-crf", "24",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    n = 0
    for i, f in c.read(every):
        coarse = np.maximum(c.silhouettes(i, w, h), moving(f, soft_clean) * MOVER)
        coarse[zone > 0] = ZONE
        for k, a in areas.items():
            hidden[k] += (coarse[a] > 0).mean() > HIDDEN_LIMIT
        enc.stdin.write(blur(f, coarse).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    part.replace(target)

    judge, seg = OccupancyJudge(models, 2), Segmenter(models, 2)
    seg.look(clean)
    goods = np.zeros((len(cam["locations"]), h, w), bool)
    rows = []
    for n_loc, l in enumerate(cam["locations"]):
        a = areas[l["id"]]
        row = {k: l[k] for k in ("id", "kind", "area", "level", "outline")}
        row["hidden_share"] = round(hidden[l["id"]] / n, 3)
        ok = a & seen1 & seen3
        row["change"] = round(float((cv2.absdiff(first, last).max(2)[ok] > 30).mean()), 3) if ok.any() else None
        if l.get("blocked"):
            row.update(status="hidden", reason=l["blocked"], score=None, changed=None)
        elif seen[a].mean() < 0.7:
            row.update(status="hidden", reason="Somebody stood in front of it almost all the time", score=None, changed=None)
        else:
            s = judge.score(clean, l["outline"], l["kind"])
            row.update(status=status(s, l["kind"]), score=round(s, 2), changed=bool(row["change"] is not None and row["change"] > CHANGE_LIMIT))
            row["reason"] = {"full": "Goods are visible", "empty": "Nothing stored here",
                             "check": "The camera image is not clear enough to decide"}[row["status"]]
        if row["status"] in ("full", "check"):
            goods[n_loc], row["shape"] = goods_outline(seg, l["outline"], w, h)
        elif row["status"] == "empty":
            goods[n_loc], row["shape"] = a, [l["outline"]]
        else:
            row["shape"] = []
        rows.append(row)
    np.savez_compressed(out / "cache" / f"goods_{number}.npz", goods=np.packbits(goods, axis=None), shape=goods.shape)
    looks = len(c.boxes)
    return {"number": number, "name": cam["name"], "aisle": cam.get("aisle"), "width": w, "height": h, "seconds": round(c.frames / c.fps, 1),
            "people_seen_share": round(sum(bool(b) for b in c.boxes.values()) / looks, 3), "locations": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--models", default="data/models")
    ap.add_argument("--out", required=True, help="also holds cache/ with the results of detect.py and silhouettes.py")
    a = ap.parse_args()
    site, out = json.loads(Path(a.site).read_text()), Path(a.out)
    jobs = [(c, n, Path(a.videos) / f"{c['id']}.mp4", out / "cache" / f"people_{c['id']}.json",
             out / "cache" / f"silhouettes_{c['id']}.npz", a.models, out)
            for n, c in enumerate(site["cameras"], 1)]
    with ProcessPoolExecutor(4) as pool:
        cams = list(pool.map(process, jobs))
    result = {"site": site["name"], "source": site["source"], "note": site["note"], "cameras": cams}
    (out / "cache" / "result.json").write_text(json.dumps(result))
    for c in cams:
        s = [l["status"] for l in c["locations"]]
        print(c["name"], {k: s.count(k) for k in ("full", "empty", "check", "hidden")},
              "changed:", [l["id"] for l in c["locations"] if l["changed"]] or "none")
