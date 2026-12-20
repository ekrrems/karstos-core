"""Step 1b: people-free still images, blurred videos and the full/empty status of every marked location."""
import argparse
import csv
import json
import shutil
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from occupancy import OccupancyJudge, status

VIDEO_FPS = 10
HIDDEN_LIMIT = 0.3   # a location counts as hidden in a frame when this much of it is covered
CHANGE_LIMIT = 0.25  # share of a location that must look different between start and end of the video


def grow(box, share, w, h):
    x0, y0, x1, y1 = box[:4]
    dx, dy = share * (x1 - x0) + 6, share * (y1 - y0) + 6
    return max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(w, int(x1 + dx)), min(h, int(y1 + dy))


class Camera:
    def __init__(self, cam, video, people):
        self.cam, self.video = cam, str(video)
        p = json.loads(people.read_text())
        self.fps, self.frames, self.step = p["fps"], p["frames"], p["step"]
        self.boxes = {int(k): v for k, v in p["boxes"].items()}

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


def blur(img, mask):
    """Coarse blocks, then smoothed: the original cannot be recovered from a few mean values."""
    h, w = img.shape[:2]
    tiny = cv2.resize(img, (w // 40, h // 40), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 12)
    out = img.copy()
    out[mask > 0] = soft[mask > 0]
    return out


def moving(img, clean):
    """Anything that differs from the clean image. Catches people the detector misses, e.g. behind racks."""
    d = cv2.absdiff(cv2.GaussianBlur(img, (0, 0), 2), clean).max(2)
    m = cv2.morphologyEx((d > 24).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 80
    return cv2.dilate(keep[label], np.ones((25, 25), np.uint8)) * 255


def process(job):
    cam, number, video, people, models, out = job
    cv2.setNumThreads(2)
    c = Camera(cam, video, people)
    (clean, seen), (first, seen1), (last, seen3) = c.clean_images()
    soft_clean = cv2.GaussianBlur(clean, (0, 0), 2)
    unseen = cv2.dilate((~seen).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
    still = blur(clean, c.zones(unseen))
    cv2.imwrite(str(out / f"camera_{number}.jpg"), still, [cv2.IMWRITE_JPEG_QUALITY, 90])

    h, w = clean.shape[:2]
    areas = {}
    for l in cam["locations"]:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(l["outline"])], 1)
        areas[l["id"]] = m > 0
    hidden = {k: 0 for k in areas}
    every = max(1, round(c.fps / VIDEO_FPS))
    target = out / f"camera_{number}.mp4"
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
         f"{c.fps / every:g}", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-threads", "2", "-crf", "24",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)
    n = 0
    for i, f in c.read(every):
        people = c.people_mask(i, f.shape, 0.12)
        mask = c.zones(cv2.bitwise_or(people, moving(f, soft_clean)))
        for k, a in areas.items():
            hidden[k] += (mask[a] > 0).mean() > HIDDEN_LIMIT
        enc.stdin.write(blur(f, mask).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")

    judge = OccupancyJudge(models, 2)
    rows = []
    for l in cam["locations"]:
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
        rows.append(row)
    looks = len(c.boxes)
    return {"number": number, "name": cam["name"], "width": w, "height": h, "seconds": round(c.frames / c.fps, 1),
            "people_seen_share": round(sum(bool(b) for b in c.boxes.values()) / looks, 3), "locations": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--models", default="data/models")
    ap.add_argument("--out", required=True, help="also holds cache/people_<camera>.json from detect.py")
    a = ap.parse_args()
    site, out = json.loads(Path(a.site).read_text()), Path(a.out)
    jobs = [(c, n, Path(a.videos) / f"{c['id']}.mp4", out / "cache" / f"people_{c['id']}.json", a.models, out)
            for n, c in enumerate(site["cameras"], 1)]
    with ProcessPoolExecutor(4) as pool:
        cams = list(pool.map(process, jobs))
    result = {"site": site["name"], "source": site["source"], "note": site["note"], "cameras": cams}
    (out / "result.js").write_text("const RESULT = " + json.dumps(result) + ";\n")
    with open(out / "occupancy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["location", "camera", "area", "level", "status", "changed_during_video", "hidden_share", "reason"])
        for c in cams:
            for l in c["locations"]:
                w.writerow([l["id"], c["name"], l["area"], l["level"], l["status"], l["changed"], l["hidden_share"], l["reason"]])
    shutil.copy(Path(__file__).parent / "page" / "index.html", out / "index.html")
    for c in cams:
        s = [l["status"] for l in c["locations"]]
        print(c["name"], {k: s.count(k) for k in ("full", "empty", "check", "hidden")},
              "changed:", [l["id"] for l in c["locations"] if l["changed"]] or "none")
