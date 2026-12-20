"""Step 4: where are people and vehicles on the shared floor plan?

People are not followed: the result is only a list of places at each moment, without any link from one moment to the
next. Vehicles are followed, and the camera with the clearest view leads: it has the most say about the position, and
the position then tells the other cameras what to cut out."""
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
TRUCK = (2.6, 1.3, 2.4)  # m, length, width and height of the space a forklift takes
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


def spread(cal, box, h, head=False):
    """Expected error of a position in meters if the box is 5 px off. Grows with the square of the distance, so the
    camera with the close, clear view gets nearly all the weight."""
    p = locate(cal, box, h)
    if p is None:
        return np.inf
    above = cal.center[2] - (PERSON_HEIGHT if head else 0)
    d2 = np.hypot(*(p - cal.center[:2])) ** 2 + above ** 2
    cut = box[0] < 8 or box[2] > 1912 or box[1] < 8 or box[3] > h - 8
    return 5 * d2 / (max(above, 0.3) * cal.K[1, 1]) * (2 if cut else 1)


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
        found = []
        for b in single_boxes(c.boxes.get(i, [])):
            mid = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            if any(v[0] <= mid[0] <= v[2] and v[1] <= mid[1] <= v[3] and (b[3] - b[1]) < 0.8 * (v[3] - v[1]) for v, _ in cars):
                continue  # the driver belongs to the vehicle
            found.append({"kind": "person", "box": [round(v) for v in b[:4]], "at": None})
        found += [{"kind": "vehicle", "box": v, "at": [float(t) for t in p]} for v, p in cars]
        looks.append(found)
    return looks


def people_now(looks, weights, n):
    """Places with a person at every look, each from all cameras that see them, weighted by how clear their view is."""
    out = []
    for t in range(n):
        seen = sorted(((weights[c][t][i], c, np.array(o["at"])) for c in range(len(looks)) for i, o in enumerate(looks[c][t])
                       if o["kind"] == "person" and np.isfinite(weights[c][t][i])), key=lambda v: v[0])
        places = []
        for err, c, p in seen:  # clearest first
            near = [q for q in places if c not in q["cams"] and np.hypot(*(q["p"] / q["w"] - p)) < TOGETHER]
            if near:
                q = min(near, key=lambda q: np.hypot(*(q["p"] / q["w"] - p)))
                q["p"], q["w"] = q["p"] + p / err ** 2, q["w"] + 1 / err ** 2
                q["cams"].add(c)
            else:
                places.append({"p": p / err ** 2, "w": 1 / err ** 2, "cams": {c}})
        out.append([q["p"] / q["w"] for q in places])
    # a place must be confirmed shortly before or after; the average of these also calms the jitter
    calm = []
    for t, places in enumerate(out):
        good = []
        for p in places:
            near = [q for u in range(max(0, t - 2), min(n, t + 3)) for q in out[u] if np.hypot(*(q - p)) < 0.7]
            if len(near) >= 3:
                good.append(np.mean(near, 0))
        calm.append([np.round(g, 2).tolist() for g in good])
    return calm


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
                open_[a]["err"][t] = found[b]["err"]
        for b, o in enumerate(found):
            if b not in used_b:
                open_.append({"cam": cam, "kind": o["kind"], "at": {t: np.array(o["at"])}, "box": {t: o["box"]}, "err": {t: o["err"]}})
                done.append(open_[-1])
        open_ = [k for k in open_ if t - max(k["at"]) <= PATIENCE]
    for k in done:  # single positions jump, the middle of five neighbors does not
        ts = sorted(k["at"])
        raw = np.array([k["at"][t] for t in ts])
        k["at"] = {t: np.median(raw[max(0, i - 2):i + 3], 0) for i, t in enumerate(ts)}
    return [k for k in done if len(k["at"]) >= 4]


def middle(group):
    """Position of a group of paths at every look. The clearest camera counts most."""
    at = {}
    for k in group:
        for t, p in k["at"].items():
            at.setdefault(t, []).append((p, 1 / k["err"][t] ** 2))
    return {t: np.average([p for p, _ in v], 0, [w for _, w in v]) for t, v in at.items()}


def clash(a, b):
    """The same camera shows both at the same time, so they are two different people."""
    return any(p["cam"] == q["cam"] and len(p["at"].keys() & q["at"].keys()) > 2 for p in a for q in b)


def follow(looks):
    cars_only = [[[o for o in found if o["kind"] == "vehicle"] for found in per_cam] for per_cam in looks]
    groups = [[k] for cam, per_cam in enumerate(cars_only) for k in paths_in_camera(per_cam, cam)]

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
    return tracks, max(map(len, looks))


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


def overlap(a, b):
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


def cut_out(job):
    """The vehicle's shape in one camera, at the place the clearest cameras agreed on."""
    cam, video, cache, sensor, still, models, number, path, start = job
    cv2.setNumThreads(2)
    cal, c = Calibration(sensor), Camera(cam, video, cache / f"people_{cam['id']}.json", cache / f"silhouettes_{cam['id']}.npz")
    clean, seg = cv2.GaussianBlur(cv2.imread(str(still)), (0, 0), 2), Segmenter(models, 2)
    shapes, boxes, how, before = {}, {}, {"model": 0, "kept": 0, "moving": 0, "none": 0}, None
    cap, i = cv2.VideoCapture(str(video)), 0
    while cap.grab():
        t = i // c.step - start
        i += 1
        if (i - 1) % c.step or not 0 <= t < len(path):
            continue
        x, y = path[t]
        go = np.subtract(path[min(t + 4, len(path) - 1)], path[max(0, t - 4)])
        a = np.arctan2(go[1], go[0]) if np.hypot(*go) > 0.2 else 0.0
        L, W, H = TRUCK
        corner = np.array([[x + l * L / 2 * np.cos(a) - w * W / 2 * np.sin(a), y + l * L / 2 * np.sin(a) + w * W / 2 * np.cos(a), z]
                           for l in (-1, 1) for w in (-1, 1) for z in (0, H)])
        u, v, z = cal.project(corner)
        ok = np.isfinite(z) & (z > 0.3)
        if ok.sum() < 4 or z[ok].max() > REACH + 2:
            before = None
            continue
        u, v = u[ok], v[ok]
        img = cap.retrieve()[1]
        h, w = img.shape[:2]
        mx, my = 0.2 * np.ptp(u), 0.15 * np.ptp(v)
        x0, y0, x1, y1 = (int(q) for q in (max(0, u.min() - mx), max(0, v.min() - my), min(w, u.max() + mx), min(h, v.max() + my)))
        if x1 - x0 < 25 or y1 - y0 < 40:
            before = None
            continue
        # The expected place only says which moving thing is meant. How big it is and where it ends is up to this
        # camera: close to the forklift it knows better than the shared position.
        n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(moving(img, clean), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)))
        inside = np.bincount(label[y0:y1, x0:x1].ravel(), minlength=n)
        inside[0] = 0
        which = int(inside.argmax())
        m = (label == which).astype(np.uint8) if inside[which] else np.zeros((h, w), np.uint8)
        if inside[which] < 0.12 * (x1 - x0) * (y1 - y0) or stats[which, cv2.CC_STAT_HEIGHT] < 0.4 * (y1 - y0):  # hidden, or not in view
            before = None
            how["none"] += 1
            continue
        ys, xs = np.where(m > 0)
        tight = [int(np.percentile(xs, 1)), int(np.percentile(ys, 1)), int(np.percentile(xs, 99)), int(np.percentile(ys, 99))]
        core = np.unravel_index(cv2.distanceTransform(m, cv2.DIST_L2, 5).argmax(), m.shape)
        seg.look(img)
        best, best_fit = None, 0
        for _, options in seg.options([tight], [core[::-1]]):
            for o in options:  # of the three suggestions take the one that matches what moves, not the model's favorite
                both = (o & (m > 0)).sum()
                fit = 2 * both / (o.sum() + (m > 0).sum())
                if fit > best_fit:
                    best, best_fit = o, fit
        if best_fit > 0.6:
            shape = best.astype(np.uint8)
            how["model"] += 1
        elif before is not None and overlap(before[1], tight) > 0.6:  # broken outline: move the last good one along
            last, last_box = before
            move = [(tight[0] + tight[2] - last_box[0] - last_box[2]) / 2, (tight[1] + tight[3] - last_box[1] - last_box[3]) / 2]
            shape = cv2.warpAffine(last, np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (w, h))
            how["kept"] += 1
        else:  # nothing better than the moving area itself
            shape = m
            how["moving"] += 1
        shape = cv2.morphologyEx(cv2.morphologyEx(shape, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        edges, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not edges:
            continue
        shape[:] = 0
        cv2.drawContours(shape, [max(edges, key=cv2.contourArea)], -1, 1, -1)  # one piece, no holes
        if best_fit > 0.6:
            before = (shape.copy(), tight)
        bx, by, bw, bh = cv2.boundingRect(shape)
        shapes[str(t + start)], boxes[str(t + start)] = shape[::2, ::2], [bx, by, bx + bw, by + bh]
    np.savez_compressed(cache / f"vehicles_{number}.npz", **shapes)
    return boxes, how


def heat(people, cars, out, plan):
    """Where was something going on? Seconds per square meter, people and vehicles together."""
    px = 50
    W, H = round((plan["x1"] - plan["x0"]) * px), round((plan["y1"] - plan["y0"]) * px)
    h = np.zeros((H, W), np.float32)
    for x, y in people + cars:
        c, r = int((x - plan["x0"]) * px), int((plan["y1"] - y) * px)
        if 0 <= c < W and 0 <= r < H:
            h[r, c] += 1
    h = cv2.GaussianBlur(h, (0, 0), 0.3 * px)
    v = np.sqrt(h / h.max())  # so quiet places still show
    low, high = np.array([184, 200, 255]), np.array([0, 60, 255])  # BGR, light to strong orange
    img = np.dstack([low + (high - low) * v[..., None], 215 * np.clip(v * 1.6 - 0.12, 0, 1)]).astype(np.uint8)
    cv2.imwrite(str(out), img)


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
    weights = []
    for per_cam, sensor in zip(looks, sensors):
        cal = Calibration(sensor)
        for t, found in enumerate(per_cam):
            for o in found:
                if o["kind"] == "person":
                    o["at"] = locate(cal, o["box"], 1080)
                d2 = np.hypot(*(np.array(o["at"]) - cal.center[:2])) ** 2 + cal.center[2] ** 2 if o["at"] is not None else np.inf
                o["err"] = spread(cal, o["box"], 1080) if o["kind"] == "person" else 5 * d2 / (cal.center[2] * cal.K[1, 1])
            people = [o["box"] for o in found if o["kind"] == "person"]
            per_cam[t] = [o for o in found if o["at"] is not None and not (o["kind"] == "vehicle" and is_group(o["box"], people))]
        weights.append([[o["err"] for o in found] for found in per_cam])
    tracks, n = follow(looks)
    people = people_now(looks, weights, n)
    cars = []
    for k in sorted(tracks, key=lambda k: min(k["looks"])):
        start, path = smooth(k)
        cars.append({"start": int(start), "path": np.round(path, 2).tolist()})
    # the driver is already counted with the vehicle
    for c in cars:
        for i, p in enumerate(c["path"]):
            t = c["start"] + i
            people[t] = [q for q in people[t] if np.hypot(q[0] - p[0], q[1] - p[1]) > 1.1]
    if len(cars) > 1:
        raise SystemExit("more than one moving vehicle: cut_out() handles only one so far")
    for c in cars:
        with ProcessPoolExecutor(4) as pool:
            done = list(pool.map(cut_out, [(*j, c["path"], c["start"]) for j in jobs]))
        c["boxes"] = {str(i): b for i, (b, _) in enumerate(done, 1)}
        for i, (_, how) in enumerate(done, 1):
            print(f"forklift in camera {i}: {how['model']} outlines from the model, {how['kept']} replaced by the last good one, {how['moving']} taken from what moves")
    (out / "tracks.json").write_text(json.dumps({"looks_per_second": 5, "looks": n, "people": people, "vehicles": cars}))
    plan = json.loads((out / "cache" / "result_map.json").read_text())["map"]
    heat([p for now in people for p in now], [p for c in cars for p in c["path"]], out / "heat.png", plan)
    count = [len(p) for p in people]
    print(f"people in view: {np.median(count):.0f} (median), at most {max(count)}; forklift tracks: {len(cars)}")


if __name__ == "__main__":
    main()
