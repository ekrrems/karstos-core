"""Step 1c: connects the outlines from frame to frame with optical flow, so they move with the people. Cached."""
import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIZE = (960, 540)  # flow and outlines
STRONG = 0.45      # score that can start a new person; weaker ones only continue a known one
SAME = 0.3         # overlap of a moved box with the next one
COAST = 10         # looks an unseen person is carried on by the flow alone
CROSSING = 0.25    # share of a box covered by another one: the two people could be mixed up


def overlap(a, b):
	both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
	return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


def single_boxes(boxes, least=STRONG):
	"""One box per person: drops boxes that mostly lie inside another one (legs only, head only)."""
	out = []
	for b in sorted((b for b in boxes if b[4] >= least), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]) * (0.5 + b[4])):
		area = (b[2] - b[0]) * (b[3] - b[1])
		inside = [max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / area for o in out]
		if not inside or max(inside) < 0.65:
			out.append(b)
	return out


class Interval:
	"""The flow between two looks, frame by frame and in both directions."""
	def __init__(self, gray, dis):
		self.there = [dis.calc(a, b, None) for a, b in zip(gray, gray[1:])]
		self.back = [dis.calc(b, a, None) for a, b in zip(gray, gray[1:])]
		self.y, self.x = np.mgrid[:SIZE[1], :SIZE[0]].astype(np.float32)

	def _pull(self, m, f):
		return cv2.remap(m, self.x + f[..., 0], self.y + f[..., 1], cv2.INTER_LINEAR)

	def forward(self, m):
		"""A mask of the first frame at every frame."""
		out = [m]
		for f in self.back:
			out.append(self._pull(out[-1], f))
		return out

	def backward(self, m):
		"""A mask of the last frame at every frame."""
		out = [m]
		for f in reversed(self.there):
			out.append(self._pull(out[-1], f))
		return out[::-1]

	def move(self, box, mask):
		"""Where a box goes until the next look: the median way of the person's pixels."""
		k = SIZE[0] / 1920
		x0, y0, x1, y1 = (int(round(v * k)) for v in box[:4])
		ys, xs = np.nonzero(mask[max(0, y0):y1, max(0, x0):x1] > 0.5)
		if len(xs) < 20:
			return list(box[:4])
		pick = np.linspace(0, len(xs) - 1, min(400, len(xs))).astype(int)
		p = np.stack([xs[pick] + max(0, x0), ys[pick] + max(0, y0)], 1).astype(np.float32)
		start = p.copy()
		for f in self.there:
			c = np.clip(p.round().astype(int), 0, (SIZE[0] - 1, SIZE[1] - 1))
			p += f[c[:, 1], c[:, 0]]
		dx, dy = np.median(p - start, 0) / k
		return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


class Links:
	"""Boxes of the same person from look to look in one camera. No names, only until the person is out of view."""
	def __init__(self):
		self.open, self.all = [], []

	def add(self, t, boxes, moved):
		"""moved: where the flow expects every open path now."""
		for strong in (True, False):
			free = [b for b in boxes if (b[4] >= STRONG) == strong]
			pairs = sorted(((overlap(m, b), a, i) for a, m in enumerate(moved) for i, b in enumerate(free) if self.open[a]["last"] < t), reverse=True)
			used = set()
			for o, a, i in pairs:
				if o < SAME or i in used or self.open[a]["last"] == t:
					continue
				used.add(i)
				self.open[a]["last"], self.open[a]["now"] = t, free[i][:4]
				self.open[a]["box"][t] = [round(v) for v in free[i][:4]]
			if strong:
				new = [b for i, b in enumerate(free) if i not in used]
		for a, m in enumerate(moved):
			if self.open[a]["last"] < t:
				self.open[a]["now"] = m
		for b in new:
			k = {"box": {t: [round(v) for v in b[:4]]}, "last": t, "now": b[:4], "crossing": set()}
			self.open.append(k)
			self.all.append(k)
		for k in self.open:
			area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
			both = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
			if any(o is not k and both(k["now"], o["now"]) > CROSSING * min(area(k["now"]), area(o["now"])) for o in self.open):
				k["crossing"].add(t)
		self.open = [k for k in self.open if t - k["last"] <= COAST]

	def paths(self):
		"""Cut where people cross: the other cameras see them apart and decide who is who."""
		out = []
		for k in self.all:
			piece = {}
			for t in range(min(k["box"]), max(k["box"]) + 1):
				if t in k["crossing"]:
					out.append(piece)
					piece = {}
				elif t in k["box"]:
					piece[t] = k["box"][t]
			out.append(piece)
		return [p for p in out if len(p) >= 5]


def steady(video, shapes, boxes, step):
	"""Outline of all people at every frame, and the linked boxes."""
	dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
	cap, links, out, window = cv2.VideoCapture(str(video)), Links(), [], deque(maxlen=3)

	def shape(i):
		return (cv2.resize(shapes[i], SIZE, interpolation=cv2.INTER_AREA) > 0).astype(np.float32) if i in shapes else np.zeros(SIZE[::-1], np.float32)

	def calm(before, after, now):
		"""A look together with its neighbors, moved to the same moment: single wrong outlines lose the vote."""
		a = before.forward(shape(now - step))[-1] if before else shape(now)
		b = after.backward(shape(now + step))[0] if after else shape(now)
		return cv2.GaussianBlur(0.25 * a + 0.5 * shape(now) + 0.25 * b, (0, 0), 1.5)

	def draw(before, this, after, start):
		n = len(this.there)
		a, b = this.forward(calm(before, this, start)), this.backward(calm(this, after, start + n))
		for k in range(n):
			out.append(np.packbits((1 - k / n) * a[k] + k / n * b[k] > 0.5))

	gray, i = [], 0
	while cap.grab():
		gray.append(cv2.cvtColor(cv2.resize(cap.retrieve()[1], SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
		if i == 0:
			links.add(0, single_boxes(boxes.get(0, []), 0.2), [])
		elif i % step == 0:
			window.append((Interval(gray, dis), i - step))
			this, start = window[-1]
			mask = shape(start)
			links.add(i // step, single_boxes(boxes.get(i, []), 0.2), [this.move(k["now"], mask) for k in links.open])
			if len(window) == 2 and start == step:
				draw(None, window[0][0], this, 0)
			elif len(window) == 3:
				draw(window[0][0], window[1][0], this, window[1][1])
			gray = gray[-1:]
		i += 1
	draw(window[-2][0], window[-1][0], None, window[-1][1])
	while len(out) < i:  # the last frames after the last look
		out.append(out[-1])
	return np.stack(out), links.paths()


def run(job):
	video, people, silhouettes, out = job
	if out.exists():
		return f"{out.name}: already done"
	cv2.setNumThreads(2)
	p = json.loads(people.read_text())
	with np.load(silhouettes) as z:
		shapes = {int(k): z[k] for k in z.files}
	outlines, links = steady(video, shapes, {int(k): v for k, v in p["boxes"].items()}, p["step"])
	part = out.with_name("part_" + out.name)
	np.savez_compressed(part, outlines=outlines, links=json.dumps(links))
	part.rename(out)
	return f"{out.name}: {len(links)} linked paths"


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("--site", required=True)
	ap.add_argument("--videos", required=True)
	ap.add_argument("--out", required=True, help="holds the results of detect.py and silhouettes.py")
	a = ap.parse_args()
	out = Path(a.out)
	jobs = [(Path(a.videos) / f"{c['id']}.mp4", out / f"people_{c['id']}.json", out / f"silhouettes_{c['id']}.npz", out / f"flow_{c['id']}.npz")
		for c in json.loads(Path(a.site).read_text())["cameras"]]
	with ProcessPoolExecutor(4) as pool:
		for line in pool.map(run, jobs):
			print(line, flush=True)
