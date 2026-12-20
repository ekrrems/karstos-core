"""How long does one frame take on this computer? Measures every step alone and saves the result, so computers can be compared.

   build/vision-venv/bin/python cctv/benchmark.py --name my-server      measure, save benchmarks/my-server.json
   build/vision-venv/bin/python cctv/benchmark.py --compare             all saved results side by side

Run scripts/run_cctv.sh once before (videos and models) and scripts/build.sh (mapping core). Close other programs."""
import argparse
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "benchmarks"


def computer():
    """Processor, cores and memory. Deliberately not the computer's name or user."""
    cpu = platform.processor()
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        else:
            cpu = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    except (OSError, TypeError):
        pass
    memory = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30) if hasattr(os, "sysconf") else None
    return {"processor": cpu, "cores": os.cpu_count(), "memory_gb": memory, "system": f"{platform.system()} {platform.machine()}"}


def cameras(a):
    """The steps for one 1920x1080 picture of a fixed camera."""
    import cv2
    import numpy as np
    from occupancy import OccupancyJudge
    from people import PeopleDetector
    from process import MOVER, blur, moving
    from segment import Segmenter

    cv2.setNumThreads(a.threads)
    times = {}

    def clock(name, f, *args):
        t = time.perf_counter()
        r = f(*args)
        times.setdefault(name, []).append(1000 * (time.perf_counter() - t))
        return r

    find, seg, judge = PeopleDetector(f"{a.models}/yolox_m.onnx", a.threads), Segmenter(a.models, a.threads), OccupancyJudge(a.models, a.threads)
    for warm in (True, False):
        times.clear()
        for c in json.loads(Path(a.site).read_text())["cameras"]:
            cap, i = cv2.VideoCapture(f"{a.videos}/{c['id']}.mp4"), 0
            first = cap.read()[1]
            if first is None:
                raise SystemExit(f"cannot read {a.videos}/{c['id']}.mp4: run scripts/run_cctv.sh once")
            soft = cv2.GaussianBlur(first, (0, 0), 2)
            while cap.grab():
                i += 1
                if i % 30 or not 1000 < i <= (1060 if warm else 1400):  # the part with people and the forklift
                    continue
                img = clock("read the picture", lambda: cap.retrieve()[1])
                boxes = clock("find people", find, img)
                if len(boxes):
                    clock("cut out shapes", lambda: (seg.look(img), seg.masks([b[:4] for b in boxes])))
                clock("blur", lambda: blur(img, moving(img, soft) * MOVER))
            for l in c["locations"][:4 if warm else None]:
                clock("full or empty, per location", judge.score, first, l["outline"], l["kind"])
    steps = {k: {"median_ms": round(float(np.median(v)), 1), "slowest_ms": round(max(v), 1), "times": len(v)} for k, v in times.items()}
    frame = sum(v["median_ms"] for k, v in steps.items() if "location" not in k)
    return {"steps": steps, "frame_ms": round(frame, 1), "frames_per_second": round(1000 / frame, 2)}


def core(folder, data):
    """The mapping core: a finished recording in one go, and the live phone simulation."""
    env = dict(os.environ, GLOG_minloglevel="2")
    with tempfile.TemporaryDirectory() as tmp:
        text = subprocess.run([f"{folder}/karstos_map", "--data", str(data), "--out", f"{tmp}/map"], capture_output=True, text=True, check=True, env=env).stdout
        n = sum(1 for _ in open(data / "frames.csv")) - 1
        s = {k: float(re.search(rf"{k} ([\d.]+)s", text)[1]) for k in ("features", "matching", "mapping")}
        live = subprocess.run([f"{folder}/karstos_live", "--headless", "--max-frames", "400", "--out", f"{tmp}/live"], capture_output=True, text=True, env=env).stdout
    m = re.search(r"exploration .*?: (\d+) frames.*?keyframe time mean (\d+) ms, slowest (\d+) ms", live, re.S)
    if not m:
        raise SystemExit("cannot read the result of karstos_live:\n" + live[-800:])
    total = sum(s.values())
    return {"recording": {"frames": n, "seconds": {**s, "total": round(total, 1)}, "frame_ms": round(1000 * total / n, 1)},
            "phone": {"frames": int(m[1]), "frame_ms": int(m[2]), "slowest_ms": int(m[3])}}


def show(results):
    rows = [("processor", lambda r: r["computer"]["processor"]), ("cores / threads used", lambda r: f"{r['computer']['cores']} / {r['threads']}"),
            ("FIXED CAMERA, one picture (ms)", lambda r: f"{r['camera']['frame_ms']:.0f}")]
    rows += [("  " + k, lambda r, k=k: f"{r['camera']['steps'][k]['median_ms']:.0f}") for k in results[0]["camera"]["steps"]]
    rows += [("  pictures per second", lambda r: f"{r['camera']['frames_per_second']:.2f}"),
             ("PHONE SIMULATION, one keyframe (ms)", lambda r: f"{r['core']['phone']['frame_ms']}" if r["core"] else "-"),
             ("RECORDING TO MAP, per frame (ms)", lambda r: f"{r['core']['recording']['frame_ms']:.0f}" if r["core"] else "-")]
    cells = [[""] + [r["name"] for r in results]] + [[n] + [f(r) for r in results] for n, f in rows]
    wide = [max(len(c[i]) for c in cells) for i in range(len(cells[0]))]
    for c in cells:
        print("  ".join(x.ljust(w) for x, w in zip(c, wide)).rstrip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="short name for this computer, such as macbook-m4")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--note", default="", help="anything that may have influenced the result")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--site", default=ROOT / "cctv/sites/warehouse_026.json")
    ap.add_argument("--videos", default=ROOT / "data/smartspaces/Warehouse_026/videos")
    ap.add_argument("--models", default=ROOT / "data/models")
    ap.add_argument("--core", default=ROOT / "build/Release", help="folder with karstos_map and karstos_live")
    a = ap.parse_args()
    if a.compare:
        saved = [json.loads(p.read_text()) for p in sorted(FOLDER.glob("*.json"))]
        if not saved:
            raise SystemExit("nothing saved yet, run with --name first")
        return show(saved)
    if not a.name or not re.fullmatch(r"[\w.-]+", a.name):
        ap.error("--name is needed: letters, digits, - and _ only")
    data = ROOT / "data/synth"
    has_core = (Path(a.core) / "karstos_map").exists() and (data / "frames.csv").exists()
    if not has_core:
        print("mapping core skipped: run scripts/build.sh and scripts/run_demo.sh first")
    r = {"name": a.name, "date": time.strftime("%Y-%m-%d"), "computer": computer(), "threads": a.threads, "runs_on": "processor only", "note": a.note,
         "camera": cameras(a), "core": core(a.core, data) if has_core else None}
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / f"{a.name}.json").write_text(json.dumps(r, indent=1) + "\n")
    show([r])
    print(f"saved as benchmarks/{a.name}.json")


if __name__ == "__main__":
    main()
