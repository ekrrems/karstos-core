"""Step 3: one floor plan and one 3D view from all cameras, with every location placed on it."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from depth import Calibration, metric_depth, relative_depth
from racks import floor_box, paint, rack_box, separate, steel

PX = 50          # floor plan pixels per meter
REACH = 11       # m, depth further away is too rough
CEILING = 3.4    # m
CELL = 0.04      # m, one 3D point per cell
SAME = 0.8       # m, the same goods seen by two cameras


def seen_through(points, me, cams):
    """Points that another camera looks through, because it sees something clearly further away in that direction."""
    bad = np.zeros(len(points), bool)
    for k, c in enumerate(cams):
        if k == me:
            continue
        h, w = c["depth"].shape
        u, v, z = c["cal"].project(points)
        i = np.where(np.isfinite(z) & (u >= 0) & (v >= 0) & (u < w) & (v < h))[0]
        other = c["depth"][v[i].astype(int), u[i].astype(int)]
        bad[i[(z[i] < other - np.maximum(0.35, 0.08 * other)) & (other < REACH)]] = True
    return bad


def bilinear(img, u, v):
    """Colors at fractional pixel positions (cv2.remap cannot handle this many at once)."""
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = (u - x)[:, None], (v - y)[:, None]
    return ((1 - b) * ((1 - a) * img[y, x] + a * img[y, x + 1]) + b * ((1 - a) * img[y + 1, x] + a * img[y + 1, x + 1])).astype(np.uint8)


def aisle_shapes(c, aisles):
    """The visible floor of every aisle in one camera picture: the known aisle borders laid over the picture, without
    the racks and goods in front of them."""
    h, w = c["depth"].shape
    ray, cal = c["cal"].rays(w, h), c["cal"]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(ray[..., 2] < -0.02, -cal.center[2] / ray[..., 2], np.nan)
    x, y = cal.center[0] + far * ray[..., 0], cal.center[1] + far * ray[..., 1]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bare = c["floor"].astype(np.uint8)
    for l, m in zip(c["info"]["locations"], c["goods"]):
        bare[m] = l["kind"] == "floor" and l["status"] == "empty"
    bare = cv2.morphologyEx(cv2.morphologyEx(bare, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    out = []
    for a in aisles:
        m = bare * ((x > a["x"][0]) & (x < a["x"][1]) & (y > a["y"][0]) & (y < a["y"][1]) & (far < REACH + 3)).astype(np.uint8)
        edges, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edges = [e for e in edges if cv2.contourArea(e) > max(1500, 0.08 * m.sum())]
        if not edges:
            continue
        m[:] = 0
        cv2.drawContours(m, edges, -1, 1, -1)
        room = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
        r, col = np.unravel_index(room.argmax(), m.shape)
        out.append({"name": a["name"], "label": [int(col), int(r)] if room.max() > 25 else None, "shape": [cv2.approxPolyDP(e, 2, True)[:, 0].tolist() for e in edges]})
    return out


def footprint(points):
    """Outline on the floor plan of the visible surface, without the stray 5 % at each end, and a middle point."""
    lo, hi = np.percentile(points, [5, 95], axis=0)
    p = points[((points >= lo) & (points <= hi)).all(1)]
    if len(p) < 50:
        return None, None
    hull = cv2.convexHull(p[:, :2].astype(np.float32))[:, 0]
    return np.round(hull, 2).tolist(), np.median(p, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--models", default="data/models")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    result = json.loads((out / "cache" / "result.json").read_text())
    layout = json.loads(Path(a.site).read_text())["plan"]
    sensors = json.loads(Path(a.calibration).read_text())["sensors"]

    cams = []
    for info, sensor in zip(result["cameras"], sensors):
        img = cv2.imread(str(out / f"camera_{info['number']}.jpg"))
        with np.load(out / "cache" / f"goods_{info['number']}.npz") as z:
            goods = np.unpackbits(z["goods"])[: np.prod(z["shape"])].reshape(z["shape"]).astype(bool)
        bare = [i for i, l in enumerate(info["locations"]) if l["kind"] == "floor" and l["status"] == "empty"]
        cal = Calibration(sensor)
        depth, points, floor, error = metric_depth(
            relative_depth(f"{a.models}/depth_anything_v2_small.onnx", img, 8), cal, goods[bare].any(0))
        cams.append(dict(info=info, img=img, goods=goods, cal=cal, depth=depth, points=points, floor=floor))
        info["floor_error_cm"] = round(100 * error, 1)
        f = cal.R[2]
        info["position"] = [round(float(v), 2) for v in cal.center]
        info["heading"] = round(float(np.arctan2(f[1], f[0])), 3)
        info["half_view"] = round(float(np.arctan(info["width"] / 2 / cal.K[0, 0])), 3)
        print(f"{info['name']}: floor height error {info['floor_error_cm']} cm")

    # 3D points: smooth surfaces only, and not where another camera proves there is nothing
    xyz, rgb = [], []
    for k, c in enumerate(cams):
        z, p = c["depth"], c["points"]
        edge = np.hypot(cv2.Sobel(z, cv2.CV_64F, 1, 0), cv2.Sobel(z, cv2.CV_64F, 0, 1)) / 8
        ok = (z > 0.9) & (z < REACH) & (edge < 0.02 * z) & (p[..., 2] > -0.15) & (p[..., 2] < CEILING)
        ok[1::2] = False
        x, col = p[ok], c["img"][ok]
        keep = ~seen_through(x, k, cams)
        xyz.append(x[keep])
        rgb.append(col[keep][:, ::-1])
    xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
    cell = np.floor(xyz / CELL).astype(np.int64)
    _, first, where, count = np.unique(cell @ np.array([1, 1 << 20, 1 << 40]), return_index=True, return_inverse=True,
                                       return_counts=True)
    xyz = np.stack([np.bincount(where, xyz[:, i]) / count for i in range(3)], 1)[count >= 2]
    rgb = np.stack([np.bincount(where, rgb[:, i].astype(float)) / count for i in range(3)], 1)[count >= 2]

    # floor plan: look up each floor point in the closest camera that really sees floor there
    x0, y0 = np.floor(np.percentile(xyz[:, :2], 0.2, axis=0) - 0.5)
    x1, y1 = np.ceil(np.percentile(xyz[:, :2], 99.8, axis=0) + 0.5)
    for c in cams:  # the cameras belong on the plan too
        x0, y0, x1, y1 = (min(x0, c["cal"].center[0] - 1), min(y0, c["cal"].center[1] - 1),
                          max(x1, c["cal"].center[0] + 1), max(y1, c["cal"].center[1] + 1))
    W, H = int((x1 - x0) * PX), int((y1 - y0) * PX)
    gx, gy = np.meshgrid(x0 + (np.arange(W) + 0.5) / PX, y1 - (np.arange(H) + 0.5) / PX)
    ground = np.stack([gx, gy, np.zeros_like(gx)], -1).reshape(-1, 3)
    plan, best = np.full((H * W, 3), 255, np.uint8), np.full(H * W, np.inf)
    for c in cams:
        h, w = c["depth"].shape
        u, v, z = c["cal"].project(ground)
        floor = cv2.morphologyEx(c["floor"].astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
        i = np.where(np.isfinite(z) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1) & (z < REACH + 2))[0]
        i = i[floor[v[i].astype(int), u[i].astype(int)] & (z[i] < best[i])]
        plan[i], best[i] = bilinear(c["img"], u[i], v[i]), z[i]
    # racks and goods from above, lighter, so the plan shows where they stand
    up = (xyz[:, 2] > 0.2) & (xyz[:, 2] < 2.4)
    order = np.argsort(xyz[up][:, 2])
    r, c_ = ((y1 - xyz[up][order, 1]) * PX).astype(int), ((xyz[up][order, 0] - x0) * PX).astype(int)
    ok = (r >= 0) & (c_ >= 0) & (r < H) & (c_ < W)
    inside = np.zeros(len(r), bool)
    for k in layout["racks"]:
        p = xyz[up][order]
        inside |= (p[:, 0] > k["x"][0]) & (p[:, 0] < k["x"][1]) & (p[:, 1] > k["y"][0]) & (p[:, 1] < k["y"][1])
    ok &= inside  # anything between the racks is an error of the depth estimate
    above = np.full((H, W, 3), 255, np.uint8)
    above[r[ok], c_[ok]] = rgb[up][order][ok][:, ::-1]
    above = cv2.erode(above, np.ones((3, 3), np.uint8)).reshape(-1, 3)
    rest = np.isinf(best)
    plan[rest] = (0.45 * above[rest] + 0.55 * 255).astype(np.uint8)
    cv2.imwrite(str(out / "floor.jpg"), plan.reshape(H, W, 3), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # every location on the plan
    for c in cams:
        h, w = c["depth"].shape
        ray = c["cal"].rays(w, h)
        for l, m in zip(c["info"]["locations"], c["goods"]):
            l["plan"] = l["middle"] = None
            if not m.any():
                continue
            if l["status"] == "empty" and l["kind"] == "floor":
                q = np.array(l["outline"]).clip([0, 0], [w - 1, h - 1])
                r = ray[q[:, 1], q[:, 0]]
                p = c["cal"].center + r * (-c["cal"].center[2] / r[:, 2])[:, None]
                l["plan"], mid = np.round(p[:, :2], 2).tolist(), p.mean(0)
            else:
                ok = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                l["plan"], mid = footprint(c["points"][ok if ok.sum() > 200 else m])
            if l["plan"]:
                l["middle"] = [round(float(v), 2) for v in mid]
    every = [l for c in cams for l in c["info"]["locations"]]
    cam_of = {l["id"]: c["info"]["number"] for c in cams for l in c["info"]["locations"]}
    for l in every:  # goods on the floor that two cameras see
        l["also"] = [o["id"] for o in every if cam_of[o["id"]] != cam_of[l["id"]] and l["middle"] and o["middle"]
                     and l["kind"] == o["kind"] == "floor" and l["status"] == o["status"] == "full"
                     and np.hypot(l["middle"][0] - o["middle"][0], l["middle"][1] - o["middle"][1]) < SAME]

    result["map"] = {"x0": float(x0), "y0": float(y0), "x1": float(x0 + W / PX), "y1": float(y0 + H / PX)}
    result["layout"] = layout
    for c in cams:
        c["info"]["aisles"] = aisle_shapes(c, layout["aisles"])

    # goods as clean boxes: racks from the known fronts, floor goods from the closest camera that sees them
    boxes = []
    for c in cams:
        for l, m in zip(c["info"]["locations"], c["goods"]):
            l["box"] = None
            if not l["middle"] or l["status"] == "empty":
                continue
            if l["kind"] == "rack":
                l["box"] = rack_box(layout, l, m, c["cal"])
            else:
                ok = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                l["box"] = floor_box(c["points"][ok])
            if l["box"]:
                boxes.append({"box": l["box"], "l": l, "c": c, "m": m})
    separate([b for b in boxes if b["l"]["kind"] == "rack"])
    distance = {b["l"]["id"]: np.linalg.norm(np.array(b["l"]["middle"]) - b["c"]["cal"].center) for b in boxes}
    xyz, rgb = steel(layout)
    parts = [(xyz, rgb)]
    for b in boxes:
        l = b["l"]
        l["box"] = [round(v, 2) for v in l["box"]]
        x_0, x_1, y_0, y_1, z_0, z_1 = l["box"]
        l["plan"] = [[x_0, y_0], [x_1, y_0], [x_1, y_1], [x_0, y_1]]
        l["middle"] = [round((x_0 + x_1) / 2, 2), round((y_0 + y_1) / 2, 2), round((z_0 + z_1) / 2, 2)]
        l["leads"] = all(distance[l["id"]] <= distance.get(o, 1e9) for o in l["also"])
        if l["leads"]:
            parts.append(paint(l["box"], b["c"]["cal"], b["img"] if "img" in b else b["c"]["img"], b["m"]))
    # the floor, straight from the cameras
    r, c_ = np.where(np.isfinite(best.reshape(H, W)))
    keep = (r % 2 == 0) & (c_ % 2 == 0)
    r, c_ = r[keep], c_[keep]
    parts.append((np.stack([x0 + (c_ + 0.5) / PX, y1 - (r + 0.5) / PX, np.zeros(len(r))], 1), plan.reshape(H, W, 3)[r, c_][:, ::-1].astype(float)))
    xyz, rgb = np.concatenate([p for p, _ in parts]), np.concatenate([c for _, c in parts])
    q = np.round(xyz * 500).astype(np.int16)  # 2 mm steps
    cloud = base64.b64encode(q.tobytes() + rgb.round().astype(np.uint8).tobytes()).decode()
    (out / "cloud.js").write_text(f'const CLOUD = {{n: {len(q)}, unit: 0.002, data: "{cloud}"}};\n')
    with open(out / "map.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(q)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f, np.c_[xyz, rgb.round()], fmt="%.3f %.3f %.3f %d %d %d")
    (out / "cache" / "result_map.json").write_text(json.dumps(result))
    print(f"{len(q)} 3D points, plan {W / PX:.0f} x {H / PX:.0f} m, same goods seen twice: "
          f"{sorted({tuple(sorted([l['id'], *l['also']])) for l in every if l['also']}) or 'none'}")


if __name__ == "__main__":
    main()
