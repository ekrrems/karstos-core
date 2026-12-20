"""Runs the dashboard on clips from other places and scores the people and vehicles on the map.

  bash scripts/test_clips.sh                      # all clips, about 650 MB, opens one dashboard per clip
  bash scripts/test_clips.sh Warehouse_017        # one clip
  build/vision-venv/bin/python cctv/test_clips.py --score     # scores of the clips already run
  build/vision-venv/bin/python cctv/test_clips.py --delete    # removes the videos and results again

Simulated clips come with the true position of everybody, so the errors are measured. Clips: NVIDIA
PhysicalAI-SmartSpaces (CC BY 4.0)."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from depth import Calibration
from flow import SIZE

HF = "https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2026"
CLIPS = {  # folder, cameras, true positions available, what is special
	"Warehouse_027": ("test", range(7), False, "real hall and narrow aisles, people standing around"),
	"Warehouse_022": ("val", range(4), True, "simulated, narrow aisles between tall racks"),
	"Warehouse_017": ("train", range(3), True, "simulated, open loading dock with a forklift"),
	"Warehouse_012": ("train", (1, 2, 3, 6), True, "simulated, open and crowded, people among robots"),
}
DATA, OUT = Path("data/test_clips"), Path("out/test_clips")
SECONDS = 60
NEAR = 1.0  # m, a dot closer than this to the true position is right
VEHICLES = {"Forklift", "PalletTruck", "Transporter"}


def fetch(name):
	part, cams, truth, _ = CLIPS[name]
	folder, url = DATA / name, f"{HF}/{part}/{name}"
	(folder / "videos").mkdir(parents=True, exist_ok=True)

	def get(to, command):
		if not to.exists():
			half = to.with_name("part_" + to.name)
			subprocess.run([*command, str(half)], check=True)
			half.rename(to)

	for c in cams:
		f = f"Camera_{c:04d}.mp4"
		get(folder / "videos" / f, ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", f"{url}/videos/{f}", "-t", str(SECONDS), "-c", "copy", "-an"])
	for f in ["calibration.json"] + ["ground_truth.json"] * truth:
		get(folder / f, ["curl", "-fsSL", "--retry", "3", f"{url}/{f}", "-o"])


def run(name):
	"""The same steps as scripts/run_cctv.sh. Shelf places and aisles are drawn by hand for every site, so here there are none."""
	folder, out = DATA / name, OUT / name
	(out / "cache").mkdir(parents=True, exist_ok=True)
	ids = [f"Camera_{c:04d}" for c in CLIPS[name][1]]
	sensors = {s["id"]: s for s in json.loads((folder / "calibration.json").read_text())["sensors"]}
	part = CLIPS[name][0]
	site = {"name": name, "source": f"NVIDIA PhysicalAI-SmartSpaces, MTMC_Tracking_2026/{part}/{name} (CC BY 4.0), first {SECONDS} s",
		"note": "Nothing was marked by hand for this site: racks, aisles and shelf places were found automatically from the floor people walked on.",
		"plan": {"racks": [], "aisles": [], "bay": 2.5, "needed_width": 2.0},
		"cameras": [{"id": i, "name": f"Camera {n}", "locations": []} for n, i in enumerate(ids, 1)]}
	(out / "site.json").write_text(json.dumps(site))
	(out / "calibration.json").write_text(json.dumps({"sensors": [sensors[i] for i in ids]}))
	site, videos, cal = ["--site", out / "site.json"], ["--videos", folder / "videos"], ["--calibration", out / "calibration.json"]
	for step, args in (("detect", site + videos + ["--out", out / "cache"]), ("silhouettes", site + videos + ["--out", out / "cache"]),
		("flow", site + videos + ["--out", out / "cache"]), ("process", site + videos + ["--out", out]), ("layout", site + cal + ["--out", out]), ("site_map", site + cal + ["--out", out]),
		("track", site + videos + cal + ["--out", out]), ("report", ["--out", out]), ("demo", ["--out", out])):
		start = time.time()
		print(f"  {step} ...", end="", flush=True)
		done = subprocess.run([sys.executable, f"cctv/{step}.py", *map(str, args)], capture_output=True, text=True)
		(out / f"{step}.log").write_text(done.stdout + done.stderr)
		print(f" {time.time() - start:.0f} s", "" if done.returncode == 0 else "FAILED: " + (done.stderr.strip().splitlines() or ["?"])[-1], flush=True)
		if done.returncode:
			return False
	return True


def jitter(outlines):
	"""How much the size of an outline changes without reason, and the share of sudden jumps, in percent."""
	a = np.unpackbits(outlines[::3], axis=1).sum(1).astype(float)
	ok, q = (a[:-2] > 500) & (a[1:-1] > 500) & (a[2:] > 500), a[:-1] > 500
	if ok.sum() < 20:
		return None
	return 100 * np.mean(np.abs(a[2:] - 2 * a[1:-1] + a[:-2])[ok] / a[1:-1][ok]), 100 * np.mean(np.abs(np.diff(a))[q] / a[:-1][q] > 0.15)


def load_truth(name, sensors, looks):
	"""True places per look of the people that a camera really shows, and of the vehicles that move.
	A driver is part of the vehicle, as on our map."""
	truth = json.loads((DATA / name / "ground_truth.json").read_text())
	at = lambda t: {o["object id"]: o for o in truth.get(str(6 * max(0, min(t, looks - 1))), [])}
	people, cars = [], []
	for t in range(looks):
		now, before, after = at(t), at(t - 5), at(t + 5)
		moving = {k: np.array(o["3d location"][:2]) for k, o in now.items() if o["object type"] in VEHICLES and
			any(k in x and np.hypot(*np.subtract(x[k]["3d location"][:2], o["3d location"][:2])) > 0.3 for x in (before, after))}
		shown = lambda o: any(b[3] - b[1] >= 60 for c, b in o["2d bounding box visible"].items() if c in sensors)
		people.append({k: np.array(o["3d location"][:2]) for k, o in now.items() if o["object type"] == "Person" and shown(o)
			and all(np.hypot(*np.subtract(o["3d location"][:2], v["3d location"][:2])) > 1.5 for v in now.values() if v["object type"] in VEHICLES)})
		cars.append({k: v for k, v in moving.items() if shown(now[k])})
	return people, cars


def pairs(dots, truth):
	"""Closest first, everybody once."""
	order = sorted((np.hypot(*(p - q)), a, b) for a, p in dots.items() for b, q in truth.items())
	used_a, used_b, out = set(), set(), []
	for d, a, b in order:
		if d < NEAR and a not in used_a and b not in used_b:
			used_a.add(a)
			used_b.add(b)
			out.append((d, a, b))
	return out


def score(name):
	out = OUT / name
	tracks = json.loads((out / "tracks.json").read_text())
	n, people = tracks["looks"], tracks["people"]
	count = [sum(k["start"] <= t < k["start"] + len(k["path"]) for k in people) for t in range(n)]
	row = {"dots": f"{min(count)} to {max(count)}", "changes": sum(a != b for a, b in zip(count, count[1:])), "vehicles": len(tracks["vehicles"])}
	ids = [c["id"] for c in json.loads((out / "site.json").read_text())["cameras"]]
	j = [x for x in (jitter(np.load(out / "cache" / f"flow_{i}.npz")["outlines"]) for i in ids) if x]
	row["people jitter %"], row["people jumps %"] = np.round(np.mean(j, 0), 1).tolist() if j else (None, None)
	j = [x for f in sorted((out / "cache").glob("vehicles_*.npz")) for x in [jitter(np.load(f)["vehicle"])] if x]
	row["vehicle jitter %"], row["vehicle jumps %"] = np.round(np.mean(j, 0), 1).tolist() if j else (None, None)
	if not CLIPS[name][2]:
		return row
	truth, cars = load_truth(name, ids, n)
	hits, wrong, total, far, last, swaps = 0, 0, 0, [], {}, 0
	for t in range(n):
		dots = {k: np.array(p["path"][t - p["start"]]) for k, p in enumerate(people)
			if 0 <= t - p["start"] < len(p["path"]) and p["seen"][t - p["start"]]}
		found = pairs(dots, truth[t])
		hits, wrong, total = hits + len(found), wrong + len(dots) - len(found), total + len(truth[t])
		for d, a, b in found:
			far.append(d)
			swaps += last.get(b, a) != a
			last[b] = a
	row.update({"true people": f"{min(map(len, truth))} to {max(map(len, truth))}", "found %": round(100 * hits / max(1, total)),
		"wrong dots %": round(100 * wrong / max(1, hits + wrong)), "error m": round(float(np.median(far)), 2) if far else None, "dot changes person": swaps})
	ours = [{k: np.array(v["path"][t - v["start"]]) for k, v in enumerate(tracks["vehicles"]) if 0 <= t - v["start"] < len(v["path"])} for t in range(n)]
	d = [min(np.hypot(*(p - q)) for q in ours[t].values()) for t in range(n) for p in cars[t].values() if ours[t]]
	moving = sum(map(len, cars))
	row.update({"moving vehicles": max(map(len, cars)), "vehicle found %": round(100 * sum(x < 2 for x in d) / max(1, moving)),
		"vehicle error m": round(float(np.median(d)), 2) if d else None, "vehicle error, worst 10% m": round(float(np.percentile(d, 90)), 2) if d else None})
	return row


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("clips", nargs="*", choices=[[], *CLIPS], help="default: all")
	ap.add_argument("--delete", action="store_true", help="remove the videos and results")
	ap.add_argument("--score", action="store_true", help="only score the results of an earlier run")
	a = ap.parse_args()
	if a.delete:
		for folder in (DATA, OUT):
			shutil.rmtree(folder, ignore_errors=True)
		return print("test clips and their results deleted")
	OUT.mkdir(parents=True, exist_ok=True)
	failed = []
	for name in a.clips or CLIPS:
		print(f"{name}: {CLIPS[name][3]}", flush=True)
		if not a.score:
			fetch(name)
		if not a.score and not run(name):
			failed.append(name)
			continue
		for k, v in score(name).items():
			print(f"    {k}: {v}", flush=True)
		print(f"  dashboard: {(OUT / name / 'index.html').resolve()}", flush=True)
	if failed:
		sys.exit("failed: " + ", ".join(failed))


if __name__ == "__main__":
	main()
