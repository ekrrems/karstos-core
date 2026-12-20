"""Racks, aisles and shelf places found by the cameras, for sites without a hand-made plan.

Where people walked there is floor. From their feet the floor is grown over the people-free still, and every floor
pixel lands exactly on the floor plan through the calibration, without guessing depth. Aisles are the straight free
corridors on that plan, racks the blocks along their sides. Corrections go into sites/<site>.json by hand."""
import json

import cv2
import numpy as np

from flow import single_boxes

PX = 10            # plan pixels per meter
TOL = 1            # color step that still counts as the same floor (2 and 3 leak into low shelves)
REACH = 16         # m at least; high, zoomed cameras see further, see reach()
WIDE = 1.2         # m, narrowest aisle
LONG = 4.0         # m, shortest aisle
DEEP = 2.5         # m, deepest rack: double racks back to back
SHALLOW = 0.8      # m
MARGIN = 1.0       # m of free floor beside an aisle that still belongs to it
BAY = 2.5          # m between two uprights, assumed
BEAMS = [1.6, 3.1] # m, shelf heights, assumed
NEEDED = 2.0       # m, free width a vehicle needs
RACK_WORDS = {"rack": (["a warehouse rack with boxes on its shelves", "pallet racking full of goods", "shelves with cardboard boxes"],
	["an empty concrete floor", "an open warehouse floor", "a bare wall"])}


def floor_in_picture(img, boxes, cal):
	"""Floor pixels: grown from where people stood, until the color changes."""
	h, w = img.shape[:2]
	feet = np.array([[(b[0] + b[2]) / 2, b[3] - 2] for v in boxes.values() for b in single_boxes(v)
		if b[3] < h - 10 and b[3] - b[1] > 60]).reshape(-1, 2)
	small = cv2.bilateralFilter(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), 9, 30, 7)
	lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
	grow = np.zeros((h // 2 + 2, w // 2 + 2), np.uint8)
	for cell in np.unique((feet // 60).astype(int), axis=0):  # one seed per 60 px cell
		x, y = feet[((feet // 60).astype(int) == cell).all(1)].mean(0) / 2
		x, y = int(x), int(min(y, h // 2 - 1))
		if not grow[y + 1, x + 1]:
			cv2.floodFill(lab, grow, (x, y), 0, (TOL,) * 3, (TOL,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
	m = cv2.morphologyEx(grow[1:-1, 1:-1], cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
	m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
	return m & (to_floor(cal, w, h)[0] < reach(cal)), len(feet)


def reach(cal):
	"""How far a camera's floor is still placed well: until one picture row covers about 7 cm."""
	return max(REACH, float(np.sqrt(0.07 * cal.center[2] * cal.K[1, 1])))


def to_floor(cal, w, h):
	"""Distance along every pixel's ray to the floor, and where it meets it."""
	ray = cal.rays(w, h)
	with np.errstate(divide="ignore", invalid="ignore"):
		far = np.where(ray[..., 2] < -0.02, -cal.center[2] / ray[..., 2], np.inf)
	return far, cal.center[0] + far * ray[..., 0], cal.center[1] + far * ray[..., 1]


def free_floor(cams):
	"""Plan grid of the floor that any camera sees free. cams: (floor mask, calibration)."""
	pts = []
	for m, cal in cams:
		far, x, y = to_floor(cal, m.shape[1], m.shape[0])
		pts.append(np.c_[x[m], y[m]])
	p = np.concatenate(pts)
	if len(p) < 1000:
		return None, None
	(x0, y0), (x1, y1) = np.percentile(p, 0.5, 0) - 1, np.percentile(p, 99.5, 0) + 1
	W, H = int((x1 - x0) * PX), int((y1 - y0) * PX)
	free = np.zeros((H, W), np.uint8)
	c, r = ((p[:, 0] - x0) * PX).astype(int), ((y1 - p[:, 1]) * PX).astype(int)
	ok = (c >= 0) & (r >= 0) & (c < W) & (r < H)
	free[r[ok], c[ok]] = 1
	return cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), (x0, y1)


def corridors(free, horizontal):
	"""Free floor that belongs to a long straight run and is wide enough: (row0, row1, col0, col1)."""
	wide, long = int(WIDE * PX), int(LONG * PX)
	k1, k2 = np.ones((1, long) if horizontal else (long, 1), np.uint8), np.ones((wide, 1) if horizontal else (1, wide), np.uint8)
	m = cv2.morphologyEx(cv2.morphologyEx(free, cv2.MORPH_OPEN, k1), cv2.MORPH_OPEN, k2)
	n, lab, st, _ = cv2.connectedComponentsWithStats(m)
	out = []
	for i in range(1, n):
		x, y, w, h, area = st[i]
		part = lab[y:y + h, x:x + w] == i
		across = np.flatnonzero((part.mean(1) if horizontal else part.mean(0)) > 0.6)  # mostly free rows (columns)
		if len(across) < wide:
			continue
		a, b = across[0], across[-1] + 1
		band = part[a:b] if horizontal else part[:, a:b]
		along = np.flatnonzero((band.mean(0) if horizontal else band.mean(1)) > 0.6)
		if len(along) < long:
			continue
		c, d = along[0], along[-1] + 1
		out.append((y + a, y + b, x + c, x + d) if horizontal else (y + c, y + d, x + a, x + b))
	return out


def racks_beside(free, aisles):
	"""Blocks along the long sides of every aisle, as deep as the floor behind them allows."""
	H, W = free.shape
	taken = np.zeros_like(free)
	for r0, r1, c0, c1, _ in aisles:
		taken[r0:r1, c0:c1] = 1
	out = []
	for r0, r1, c0, c1, horizontal in aisles:
		g, t = (free, taken) if horizontal else (free.T, taken.T)
		a0, a1, s0, s1 = (r0, r1, c0, c1) if horizontal else (c0, c1, r0, r1)
		for side in (-1, 1):
			edge = a0 - 1 if side < 0 else a1
			gap, depth = [], []
			inside = lambda k: 0 <= edge + side * k < g.shape[0]
			for col in range(s0, s1):  # free margin of the aisle, then how far the blocked floor goes
				k = 0
				while k < MARGIN * PX and inside(k) and g[edge + side * k, col]:
					k += 1
				j = 0
				while j < DEEP * PX and inside(k + j) and not g[edge + side * (k + j), col] and not t[edge + side * (k + j), col]:
					j += 1
				gap.append(k)
				depth.append(j if j >= SHALLOW * PX and k < MARGIN * PX else 0)
			depth, gap = np.array(depth), np.array(gap)
			runs = np.flatnonzero(np.diff(np.r_[0, depth > 0, 0]))
			for s, e in zip(runs[::2], runs[1::2]):
				if e - s < 2 * BAY * PX * 0.8:  # a rack is at least two bays long
					continue
				d, m = int(np.median(depth[s:e])), int(np.median(gap[s:e]))
				near, far_ = (edge - m - d + 1, edge - m + 1) if side < 0 else (edge + m, edge + m + d)
				box = (near, far_, s0 + s, s0 + e) if horizontal else (s0 + s, s0 + e, near, far_)
				out.append({"box": box, "horizontal": horizontal, "face": far_ if side < 0 else near})
	return out


def looks_like_rack(judge, imgs, cals, along, face, toward, lo, hi):
	"""Does the front of a block look like shelving in the camera that faces it best? Unseen floor is not a rack.
	toward: +1 or -1, the side of the front where the aisle is."""
	corners = [(a, face, z) if along == "x" else (face, a, z) for a, z in ((lo, 0.2), (hi, 0.2), (hi, 2.0), (lo, 2.0))]
	best = (0, None)
	for img, cal in zip(imgs, cals):
		u, v, z = cal.project(np.array(corners, float))
		if not np.isfinite(z).all() or z.min() < 1 or z.max() > reach(cal):
			continue
		if (cal.center[1 if along == "x" else 0] - face) * toward <= 0:  # sees it from behind
			continue
		h, w = img.shape[:2]
		poly = np.c_[u, v].clip([0, 0], [w - 1, h - 1]).astype(np.int32)
		area = cv2.contourArea(poly.astype(np.float32))
		if area > max(3000, best[0]):
			best = (area, judge.score(img, poly, "rack"))
	return best[1] is not None and best[1] > 0


def find(cams_in, sensors_cal, boxes, models="data/models"):
	"""Plan dict (racks, aisles) like in sites/<site>.json, or None when too little floor was seen.
	cams_in: still images; sensors_cal: calibrations; boxes: detections per camera."""
	cams, seeds = [], 0
	for img, cal, b in zip(cams_in, sensors_cal, boxes):
		m, n = floor_in_picture(img, b, cal)
		cams.append((m, cal))
		seeds += n
	free, (x0, y1) = free_floor(cams)
	if free is None:
		return None, cams
	to_x, to_y = lambda c: round(float(x0 + c / PX), 2), lambda r: round(float(y1 - r / PX), 2)
	found = [(*a, True) for a in corridors(free, True)] + [(*a, False) for a in corridors(free, False)]
	aisles, kept = [], []
	for r0, r1, c0, c1, horizontal in sorted(found, key=lambda a: (-(a[1] - a[0]) * (a[3] - a[2]))):
		# open floor is a corridor both ways: keep it once
		if any(max(0, min(r1, k[1]) - max(r0, k[0])) * max(0, min(c1, k[3]) - max(c0, k[2])) > 0.7 * (r1 - r0) * (c1 - c0) for k in kept):
			continue
		kept.append((r0, r1, c0, c1))
		aisles.append({"name": f"Aisle {len(aisles) + 1}", "along": "x" if horizontal else "y", "x": [to_x(c0), to_x(c1)], "y": [to_y(r1), to_y(r0)]})
	from occupancy import OccupancyJudge
	judge, racks = OccupancyJudge(models, 4, RACK_WORDS), []
	for k in racks_beside(free, [(*a[:4], a[4]) for a in found]):
		r0, r1, c0, c1 = k["box"]
		x, y = [to_x(c0), to_x(c1)], [to_y(r1), to_y(r0)]
		along, face = ("x", to_y(k["face"])) if k["horizontal"] else ("y", to_x(k["face"]))
		middle = np.mean(y if along == "x" else x)
		if looks_like_rack(judge, cams_in, sensors_cal, along, face, np.sign(face - middle), *(x if along == "x" else y)):
			racks.append({"name": f"Rack {len(racks) + 1}", "x": x, "y": y, "beams": BEAMS, "found": True})
	return {"note": "Found by layout.py from the floor people walked on. Bays and shelf heights are assumed.",
		"racks": racks, "bay": BAY, "aisles": aisles, "needed_width": NEEDED}, cams


def blocks(rack, eye, target):
	"""Does the line of sight from the camera to a point cross this rack's footprint below its top?"""
	top = rack["beams"][-1] + 1.0
	for f in np.linspace(0.02, 0.98, 60):
		p = eye + f * (target - eye)
		if rack["x"][0] < p[0] < rack["x"][1] and rack["y"][0] < p[1] < rack["y"][1] and p[2] < top:
			return True
	return False


def judge(out, number, places, models):
	"""Full, empty or unclear for every shelf place found, on the people-free still, as process.py does for drawn ones."""
	from occupancy import OccupancyJudge, status
	from process import goods_outline
	from segment import Segmenter
	img = cv2.imread(str(out / f"camera_{number}.jpg"))
	h, w = img.shape[:2]
	judge_, seg = OccupancyJudge(models, 4), Segmenter(models, 4)
	seg.look(img)
	goods, rows = np.zeros((len(places), h, w), bool), []
	for n, l in enumerate(places):
		s = judge_.score(img, l["outline"], l["kind"])
		row = {k: l[k] for k in ("id", "kind", "area", "level", "outline")}
		row.update(hidden_share=0, change=None, changed=None, score=round(s, 2), status=status(s, l["kind"]), found=True)
		row["reason"] = {"full": "Goods are visible", "empty": "Nothing stored here", "check": "The camera image is not clear enough to decide"}[row["status"]]
		if row["status"] == "empty":
			goods[n], row["shape"] = cv2.fillPoly(np.zeros((h, w), np.uint8), [np.array(l["outline"])], 1) > 0, [l["outline"]]
		else:
			goods[n], row["shape"] = goods_outline(seg, l["outline"], w, h)
		rows.append(row)
	np.savez_compressed(out / "cache" / f"goods_{number}.npz", goods=np.packbits(goods, axis=None), shape=goods.shape)
	return rows


def shelf_places(plan, cal, w, h, number):
	"""Rack fronts facing an aisle, split into bays and levels, as outlines in one camera's picture."""
	out = []
	for k, r in enumerate(plan["racks"], 1):
		if not r.get("found"):
			continue
		along = "x" if r["x"][1] - r["x"][0] >= r["y"][1] - r["y"][0] else "y"
		lo, hi = r[along]
		other = "y" if along == "x" else "x"
		for face in r[other]:  # both long sides; only the one the camera looks at is kept
			n = max(1, round((hi - lo) / BAY))
			levels = [0.0, *r["beams"], r["beams"][-1] + 1.0]
			for b in range(n):
				a0, a1 = lo + (hi - lo) * b / n, lo + (hi - lo) * (b + 1) / n
				for j, (z0, z1) in enumerate(zip(levels, levels[1:])):
					corners = [(a, face, z) if along == "x" else (face, a, z) for a, z in ((a0, z0), (a1, z0), (a1, z1), (a0, z1))]
					u, v, z = cal.project(np.array(corners, float))
					if not np.isfinite(z).all() or z.max() > reach(cal) or z.min() < 1:
						continue
					mid = np.mean(corners, 0)
					normal = np.array([0, 1, 0] if along == "x" else [1, 0, 0]) * (1 if face == r[other][1] else -1)
					if normal @ (cal.center - mid) <= 0:  # its back side
						continue
					if any(blocks(o, cal.center, mid) for i, o in enumerate(plan["racks"], 1) if i != k):  # another rack is in the way
						continue
					poly = np.c_[u, v].clip([0, 0], [w - 1, h - 1])
					if cv2.contourArea(poly.astype(np.float32)) < 2500:
						continue
					level = ["Floor", "Middle", "Top"][min(j, 2)]
					out.append({"id": f"{number}-R{k}-{'FMT'[min(j, 2)]}{b + 1}", "kind": "rack", "area": f"Rack {k}", "level": level,
						"outline": np.round(poly).astype(int).tolist(), "found": True})
	return out


def main():
	import argparse
	from pathlib import Path
	from depth import Calibration
	ap = argparse.ArgumentParser()
	ap.add_argument("--site", required=True)
	ap.add_argument("--calibration", required=True)
	ap.add_argument("--models", default="data/models")
	ap.add_argument("--out", required=True, help="holds camera_<n>.jpg from process.py and cache/people_<camera>.json")
	a = ap.parse_args()
	out, site = Path(a.out), json.loads(Path(a.site).read_text())
	if site["plan"]["racks"] or site["plan"]["aisles"]:
		print("the site file has a plan: nothing to find")
		return
	sensors = {s["id"]: s for s in json.loads(Path(a.calibration).read_text())["sensors"]}
	cams = site["cameras"]
	imgs = [cv2.imread(str(out / f"camera_{n}.jpg")) for n in range(1, len(cams) + 1)]
	cals = [Calibration(sensors[c["id"]]) for c in cams]
	boxes = [json.loads((out / "cache" / f"people_{c['id']}.json").read_text())["boxes"] for c in cams]
	plan, floors = find(imgs, cals, boxes, a.models)
	if plan is None:
		print("too little floor seen: no layout")
		return
	places = [shelf_places(plan, cal, img.shape[1], img.shape[0], n) for n, (cal, img) in enumerate(zip(cals, imgs), 1)]
	(out / "cache" / "layout.json").write_text(json.dumps({"plan": plan, "places": places}))
	result = json.loads((out / "cache" / "result.json").read_text())
	for c, p in zip(result["cameras"], places):
		if not c["locations"]:  # places drawn by hand win
			c["locations"] = judge(out, c["number"], p, a.models)
			c["aisle"] = None
	(out / "cache" / "result.json").write_text(json.dumps(result))
	for n, (m, _) in enumerate(floors, 1):
		cv2.imwrite(str(out / "cache" / f"floor_{n}.png"), m.astype(np.uint8) * 255)
	print(f"{len(plan['aisles'])} aisles, {len(plan['racks'])} racks, shelf places per camera: {[len(p) for p in places]}")
	for x in plan["aisles"]:
		print(f"  {x['name']}: x {x['x']}, y {x['y']}")
	for x in plan["racks"]:
		print(f"  {x['name']}: x {x['x']}, y {x['y']}")


if __name__ == "__main__":
	main()
