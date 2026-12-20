"""Step 4: follow people and vehicles across all cameras on the shared floor plan.

Tracks are numbers for this video only. Nothing about a person's look is stored or compared: positions on the floor
are the only link between cameras and between moments."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from depth import Calibration
from occupancy import OccupancyJudge
from process import Camera, moving
from segment import Segmenter

PERSON_HEIGHT = 1.7   # m, used when the feet are hidden
TOGETHER = 1.4        # m, two paths in different cameras that stay this close are the same person
STEP = 0.9            # m between two looks (0.2 s), generous because single positions are rough
PATIENCE = 8          # looks a path inside one camera may be interrupted
GAP = 50              # looks between two parts of the same track (hidden behind goods, between cameras)
WALK = 0.3            # m per look while out of sight
MIN_LOOKS = 20        # 4 s, shorter tracks are noise
REACH = 13            # m from the camera


def on_plane(cal, u, v, z):
    """Where the ray through a pixel crosses the horizontal plane at height z."""
    d = np.array([(u - cal.K[0, 2]) / cal.K[0, 0], (v - cal.K[1, 2]) / cal.K[1, 1], 1.0]) @ cal.R
    if d[2] > -0.02:
        return None
    s = (z - cal.center[2]) / d[2]
    return cal.center[:2] + s * d[:2] if s < REACH else None


def single_boxes(boxes):
    """One box per person: drops boxes that mostly lie inside another one (legs only, head only)."""
    out = []
    for b in sorted((b for b in boxes if b[4] >= 0.45), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]) * (0.5 + b[4])):
        area = (b[2] - b[0]) * (b[3] - b[1])
        inside = [max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / area for o in out]
        if not inside or max(inside) < 0.65:
            out.append(b)
    return out


def height_at(cal, u, v, floor):
    """How tall something standing at `floor` is if its top is at pixel (u, v)."""
    d = np.array([(u - cal.K[0, 2]) / cal.K[0, 0], (v - cal.K[1, 2]) / cal.K[1, 1], 1.0]) @ cal.R
    s = np.hypot(*(floor - cal.center[:2])) / np.hypot(*d[:2])
    return cal.center[2] + s * d[2]


def locate(cal, box, h):
    """Feet first. A head is only about 1 m below the camera, so from far away a few pixels move it by meters:
    it is used only when the feet cannot be right (hidden behind goods, or outside the picture)."""
    u, top = (box[0] + box[2]) / 2, box[1] + 0.02 * (box[3] - box[1])
    feet = None if box[3] > h - 12 else on_plane(cal, u, box[3] - 4, 0.0)
    if feet is not None and (box[1] < 12 or 1.25 < height_at(cal, u, top, feet) < 2.3):
        return feet
    return None if box[1] < 12 else on_plane(cal, u, top, PERSON_HEIGHT)


VEHICLE_WORDS = {"vehicle": (["a forklift truck", "a red forklift in a warehouse", "a reach truck with forks"],
                             ["people standing in a warehouse", "a person walking", "light on a concrete floor",
                              "cardboard boxes on a shelf", "an empty warehouse aisle"])}


def vehicles(mask, cal, h, w):
    """Large moving things: at least 1.6 m high and 0.8 m wide where they touch the floor."""
    out = []
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, bw, bh, area in stats[1:]:
        if area < 0.35 * bw * bh or y + bh > h - 12 or bh < 60:
            continue
        base = on_plane(cal, x + bw / 2, y + bh, 0.0)
        if base is None:
            continue
        z = (cal.R @ np.array([*base, 0.0]) + cal.t)[2]
        if bh * z / cal.K[1, 1] > 1.6 and bw * z / cal.K[0, 0] > 0.8:
            away = base - cal.center[:2]
            out.append(([int(x), int(y), int(x + bw), int(y + bh)], base + 0.5 * away / np.hypot(*away)))
    return out


def is_group(v, people):
    """A few people close together look like one big moving thing. A driver is clearly smaller than the vehicle."""
    return any(v[0] - 8 <= (p[0] + p[2]) / 2 <= v[2] + 8 and p[3] - p[1] > 0.7 * (v[3] - v[1]) for p in people)


def observe(job):
    cam, video, cache, sensor, still, models, number = job
    cv2.setNumThreads(2)
    cal, c = Calibration(sensor), Camera(cam, video, cache / f"people_{cam['id']}.json", cache / f"silhouettes_{cam['id']}.npz")
    clean = cv2.GaussianBlur(cv2.imread(str(still)), (0, 0), 2)
    zone, looks, judge, seg = None, [], OccupancyJudge(models, 2, VEHICLE_WORDS), Segmenter(models, 2)
    shapes = {}
    for i, f in c.read(c.step):
        h, w = f.shape[:2]
        zone = c.zones(np.zeros((h, w), np.uint8)) if zone is None else zone
        m = moving(f, clean)
        m[zone > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        cars = []
        for v, _ in vehicles(m, cal, h, w):
            if judge.score(f, [v[:2], [v[2], v[1]], v[2:], [v[0], v[3]]], "vehicle") <= 1.5:
                continue
            # the moving area also holds its shadow, its light and people next to it: cut out the vehicle alone
            part = np.zeros_like(m)
            part[v[1]:v[3], v[0]:v[2]] = m[v[1]:v[3], v[0]:v[2]]
            core = np.unravel_index(cv2.distanceTransform(part, cv2.DIST_L2, 5).argmax(), part.shape)
            seg.look(f)
            alone = cv2.morphologyEx(seg.masks([v], [core[::-1]])[0].astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
            exact = vehicles(alone, cal, h, w)
            if exact:
                cars.append(max(exact, key=lambda e: (e[0][2] - e[0][0]) * (e[0][3] - e[0][1])))
                shapes[str(i)] = np.maximum(shapes.get(str(i), 0), alone[::2, ::2])
        found = []
        for b in single_boxes(c.boxes.get(i, [])):
            mid = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            if any(v[0] <= mid[0] <= v[2] and v[1] <= mid[1] <= v[3] and (b[3] - b[1]) < 0.8 * (v[3] - v[1]) for v, _ in cars):
                continue  # the driver belongs to the vehicle
            found.append({"kind": "person", "box": [round(v) for v in b[:4]], "at": None})
        found += [{"kind": "vehicle", "box": v, "at": [float(t) for t in p]} for v, p in cars]
        looks.append(found)
    np.savez_compressed(cache / f"vehicles_{number}.npz", **shapes)
    return looks


def paths_in_camera(looks, cam):
    """Connects the positions seen by one camera."""
    done, open_ = [], []
    for t, found in enumerate(looks):
        pairs = []
        for a, k in enumerate(open_):
            last = max(k["at"])
            for b, o in enumerate(found):
                d = np.hypot(*(k["at"][last] - np.array(o["at"])))
                p, q = k["box"][last], o["box"]
                both = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
                # shared part of both boxes together: somebody standing behind somebody else scores low
                overlap = both / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - both)
                near = d < STEP + WALK * (t - last - 1) or (overlap > 0.6 and d < 2.5)
                if k["kind"] == o["kind"] and near:
                    pairs.append((d - overlap, a, b))
        used_a, used_b = set(), set()
        for _, a, b in sorted(pairs):
            if a not in used_a and b not in used_b:
                used_a.add(a)
                used_b.add(b)
                open_[a]["at"][t], open_[a]["box"][t] = np.array(found[b]["at"]), found[b]["box"]
        for b, o in enumerate(found):
            if b not in used_b:
                open_.append({"cam": cam, "kind": o["kind"], "at": {t: np.array(o["at"])}, "box": {t: o["box"]}})
                done.append(open_[-1])
        open_ = [k for k in open_ if t - max(k["at"]) <= PATIENCE]
    for k in done:  # single positions jump, the middle of five neighbors does not
        ts = sorted(k["at"])
        raw = np.array([k["at"][t] for t in ts])
        k["at"] = {t: np.median(raw[max(0, i - 2):i + 3], 0) for i, t in enumerate(ts)}
    return [k for k in done if len(k["at"]) >= 4]


def middle(group):
    """Mean position of a group of paths at every look."""
    at = {}
    for k in group:
        for t, p in k["at"].items():
            at.setdefault(t, []).append(p)
    return {t: np.mean(p, 0) for t, p in at.items()}


def clash(a, b):
    """The same camera shows both at the same time, so they are two different people."""
    return any(p["cam"] == q["cam"] and len(p["at"].keys() & q["at"].keys()) > 2 for p in a for q in b)


def follow(looks):
    groups = [[k] for cam, per_cam in enumerate(looks) for k in paths_in_camera(per_cam, cam)]

    def join(cost):
        """Joins the best pair again and again until nothing fits any more."""
        while True:
            best = None
            for i in range(len(groups)):
                for j in range(i):
                    if groups[i][0]["kind"] == groups[j][0]["kind"] and not clash(groups[i], groups[j]):
                        c = cost(middle(groups[i]), middle(groups[j]), groups[i][0]["kind"])
                        if c is not None and (best is None or c < best[0]):
                            best = (c, i, j)
            if best is None:
                return
            groups[best[2]] += groups.pop(best[1])

    def side_by_side(a, b, kind):
        both = sorted(a.keys() & b.keys())
        if len(both) < 4:
            return None
        d = np.median([np.hypot(*(a[t] - b[t])) for t in both])
        # a few shared moments prove little: long company counts more than a lucky short encounter
        return d + 4 / len(both) if d < TOGETHER * (3 if kind == "vehicle" else 1) else None

    def one_after_other(a, b, kind):
        if min(a) > min(b):
            a, b = b, a
        gap = min(b) - max(a)
        if not -4 < gap <= GAP:
            return None
        d = np.hypot(*(a[max(a)] - b[min(b)]))
        return d + 0.05 * gap if d < 1.2 + WALK * max(0, gap) and d < 5 else None

    join(side_by_side)
    join(one_after_other)
    join(side_by_side)  # longer paths can now be compared again
    tracks = []
    for g in groups:
        at = middle(g)
        if len(at) < MIN_LOOKS:
            continue
        if g[0]["kind"] == "vehicle":  # parked ones only flicker
            p = np.array([at[t] for t in sorted(at)])
            if np.hypot(*(np.median(p[-5:], 0) - np.median(p[:5], 0))) < 3 and np.ptp(p, 0).max() < 5:
                continue
        tracks.append({"kind": g[0]["kind"], "looks": {
            t: {"at": at[t], "seen": {k["cam"]: k["box"][t] for k in g if t in k["box"]},
                "each": [k["at"][t] for k in g if t in k["at"]]} for t in at}})
    cars = [k["looks"] for k in tracks if k["kind"] == "vehicle"]

    def drives(k):
        """Moves together with a vehicle: the driver, already counted with it."""
        near = [np.hypot(*(v["at"] - c[t]["at"])) for c in cars for t, v in k["looks"].items() if t in c]
        return len(near) > 0.5 * len(k["looks"]) and np.median(near) < 1.6

    return [k for k in tracks if k["kind"] == "vehicle" or not drives(k)], max(map(len, looks))


def smooth(track):
    """Fills short gaps and evens out the path."""
    t = np.array(sorted(track["looks"]))
    p = np.array([track["looks"][i]["at"] for i in t])
    full = np.arange(t[0], t[-1] + 1)
    p = np.stack([np.interp(full, t, p[:, k]) for k in (0, 1)], 1)
    r = 4
    pad = np.vstack([np.repeat(p[:1], r, 0), p, np.repeat(p[-1:], r, 0)])
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / 2.0) ** 2)
    return t[0], np.stack([np.convolve(pad[:, k], w / w.sum(), "valid") for k in (0, 1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--models", default="data/models")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, cams = Path(a.out), json.loads(Path(a.site).read_text())["cameras"]
    sensors = json.loads(Path(a.calibration).read_text())["sensors"]
    jobs = [(c, Path(a.videos) / f"{c['id']}.mp4", out / "cache", s, out / f"camera_{n}.jpg", a.models, n)
            for n, (c, s) in enumerate(zip(cams, sensors), 1)]
    seen = out / "cache" / "observations.json"
    if not seen.exists():
        with ProcessPoolExecutor(4) as pool:
            seen.write_text(json.dumps(list(pool.map(observe, jobs))))
    looks = json.loads(seen.read_text())
    for per_cam, sensor in zip(looks, sensors):
        cal = Calibration(sensor)
        for t, found in enumerate(per_cam):
            for o in found:
                if o["kind"] == "person":
                    o["at"] = locate(cal, o["box"], 1080)
            people = [o["box"] for o in found if o["kind"] == "person"]
            per_cam[t] = [o for o in found if o["at"] is not None and not (o["kind"] == "vehicle" and is_group(o["box"], people))]
    tracks, n = follow(looks)
    apart, data, count = [], [], {"person": 0, "vehicle": 0}
    for k in sorted(tracks, key=lambda k: min(k["looks"])):
        count[k["kind"]] += 1
        start, path = smooth(k)
        data.append({"id": f"{'P' if k['kind'] == 'person' else 'V'}{count[k['kind']]}", "kind": k["kind"], "start": int(start),
                     "path": np.round(path, 2).tolist(),
                     "boxes": {str(t): {str(c + 1): b for c, b in v["seen"].items()} for t, v in k["looks"].items()}})
        for t, v in k["looks"].items():
            if k["kind"] == "person" and len(v["seen"]) > 1:
                at = v["each"]
                apart += [np.hypot(*(np.array(at[i]) - at[j])) for i in range(len(at)) for j in range(i)]
    (out / "tracks.json").write_text(json.dumps({"looks_per_second": 5, "looks": n, "tracks": data}))
    for d in data:
        p = np.array(d["path"])
        print(f"{d['id']}: {d['start'] / 5:.1f} to {(d['start'] + len(p)) / 5:.1f} s, cameras "
              f"{sorted({c for b in d['boxes'].values() for c in b})}, walked {np.hypot(*np.diff(p, axis=0).T).sum():.1f} m")
    if apart:
        print(f"same person in two cameras: {len(apart)} times, positions {100 * np.median(apart):.0f} cm apart (median)")


if __name__ == "__main__":
    main()
