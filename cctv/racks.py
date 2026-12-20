"""Rebuilds racks and goods as clean surfaces.

The rack fronts are known from the rack feet, so a segmented pallet needs no depth estimate: the rays through its pixels
meet the rack front at its true place. Its surfaces are then painted with the pixels of the camera that sees it."""
import cv2
import numpy as np

DEEP = 1.0    # m, depth of one pallet place
GRID = 0.025  # m between painted points
STEEL = {"upright": (52, 92, 78), "beam": (214, 74, 38)}  # RGB


def home(plan, middle, camera):
    """The rack a location belongs to and the front (y) facing the camera."""
    def away(r):
        return (max(r["x"][0] - middle[0], middle[0] - r["x"][1], 0) ** 2 + max(r["y"][0] - middle[1], middle[1] - r["y"][1], 0) ** 2)
    rack = min(plan["racks"], key=away)
    return rack, min(rack["y"], key=lambda y: abs(y - camera[1]))


def on_front(cal, mask, y):
    """x and z where the rays through the mask's pixels meet the vertical plane at y."""
    v, u = np.where(mask)
    pick = np.linspace(0, len(u) - 1, min(len(u), 6000)).astype(int)
    k = cal.K
    d = np.stack([(u[pick] - k[0, 2]) / k[0, 0], (v[pick] - k[1, 2]) / k[1, 1], np.ones(len(pick))], 1) @ cal.R
    s = (y - cal.center[1]) / d[:, 1]
    ok = s > 0
    return cal.center[0] + s[ok] * d[ok, 0], cal.center[2] + s[ok] * d[ok, 2]


def rack_box(plan, loc, mask, cal):
    """Box (x0, x1, y0, y1, z0, z1) of goods in a rack."""
    rack, front = home(plan, loc["middle"], cal.center)
    x, z = on_front(cal, cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), front)
    if len(x) < 50:
        return None
    levels = [0.0, *rack["beams"], rack["beams"][-1] + 1.4]
    n = {"Floor": 0, "Middle": 1, "Top": 2}[loc["level"]]
    z0 = levels[n] + (0.05 if n else 0)
    # looking down, the top of the goods also meets the plane, above the real upper edge: stay below the next beam
    z1 = float(np.clip(np.percentile(z, 90), z0 + 0.3, levels[n + 1] - 0.15))
    x0, x1 = np.percentile(x, [4, 96])
    if x1 - x0 > 1.6:  # seen from the side, its flank is included
        mid = np.median(x)
        x0, x1 = mid - 0.8, mid + 0.8
    x0, x1 = max(x0, rack["x"][0]), min(x1, rack["x"][1])
    back = front + DEEP * (1 if front == min(rack["y"]) else -1)
    return None if x1 - x0 < 0.2 else [float(x0), float(x1), *sorted((front, back)), z0, z1]


def floor_box(points):
    """Box of goods standing on the floor, from the estimated depth, which is good close to the floor."""
    lo, hi = np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)
    return [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), 0.0, float(max(hi[2], 0.2))]


def separate(boxes):
    """Neighbors must not overlap: the border goes halfway."""
    for a in boxes:
        for b in boxes:
            same_place = abs(a["box"][4] - b["box"][4]) < 0.3 and abs(a["box"][2] - b["box"][2]) < 0.3
            if a is b or not same_place or a["box"][0] > b["box"][0]:
                continue
            over = a["box"][1] - b["box"][0]
            if over > 0:
                a["box"][1] -= over / 2 + 0.02
                b["box"][0] += over / 2 + 0.02


def paint(box, cal, img, mask):
    """Points on all sides of a box but the bottom, colored by what the camera sees there."""
    x0, x1, y0, y1, z0, z1 = box
    X, Y, Z = (np.arange(a, b + GRID / 2, GRID) for a, b in ((x0, x1), (y0, y1), (z0, z1)))
    sides = [(np.stack(np.meshgrid(X, [y], Z), -1).reshape(-1, 3), (0, s, 0)) for y, s in ((y0, -1), (y1, 1))]
    sides += [(np.stack(np.meshgrid([x], Y, Z), -1).reshape(-1, 3), (s, 0, 0)) for x, s in ((x0, -1), (x1, 1))]
    sides += [(np.stack(np.meshgrid(X, Y, [z1]), -1).reshape(-1, 3), (0, 0, 1))]
    h, w = mask.shape
    usual = np.median(img[mask], 0)
    points, colors = [], []
    for p, normal in sides:
        col = np.tile(usual * (1.0 if normal[2] else 0.8), (len(p), 1))
        if ((cal.center - p.mean(0)) @ normal) > 0:  # this side faces the camera
            u, v, z = cal.project(p)
            ok = np.isfinite(z) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            i = np.where(ok)[0]
            i = i[mask[v[i].astype(int), u[i].astype(int)]]
            col[i] = img[v[i].astype(int), u[i].astype(int)]
        points.append(p)
        colors.append(col[:, ::-1])
    return np.concatenate(points), np.concatenate(colors)


def steel(plan):
    """Uprights and beams of all racks."""
    points, colors = [], []

    def bar(a, b, thick, kind):
        a, b = np.array(a, float), np.array(b, float)
        n = int(np.linalg.norm(b - a) / GRID) + 1
        line = a + (b - a) * np.linspace(0, 1, n)[:, None]
        axis = int(np.argmax(np.abs(b - a)))
        o = np.linspace(-thick / 2, thick / 2, max(2, int(thick / GRID) + 1))
        for p in o:
            for q in o:
                if max(abs(p), abs(q)) > thick / 2 - 1e-6:
                    shift = np.insert([p, q], axis, 0.0)
                    points.append(line + shift)
                    colors.append(np.tile(STEEL[kind], (n, 1)))

    for r in plan["racks"]:
        top = r["beams"][-1] + 1.2
        n = max(1, round((r["x"][1] - r["x"][0]) / plan["bay"]))
        for x in np.linspace(*r["x"], n + 1):
            for y in (r["y"][0], np.mean(r["y"]), r["y"][1]):
                bar((x, y, 0), (x, y, top), 0.08, "upright")
        for z in r["beams"]:
            for y in r["y"]:
                bar((r["x"][0], y, z - 0.05), (r["x"][1], y, z - 0.05), 0.09, "beam")
    return np.concatenate(points), np.concatenate(colors).astype(float)
