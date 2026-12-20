"""Packs the finished dashboard into one HTML file that works without anything else: for sharing or as a web page.

   build/vision-venv/bin/python cctv/export_page.py --out out/cctv/warehouse_026 --to docs/index.html

The videos are made smaller. People are blurred in them, but look through the page before you publish it."""
import argparse
import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder written by scripts/run_cctv.sh")
    ap.add_argument("--to", required=True)
    ap.add_argument("--width", type=int, default=800, help="width of the videos")
    a = ap.parse_args()
    out, files = Path(a.out), {}
    page = (Path(__file__).parent / "page" / "index.html").read_text()
    result = (out / "result.js").read_text()
    cameras = len(json.loads(result[len("const RESULT = "):].rstrip().rstrip(";"))["cameras"])

    def add(name, kind, data):
        files[name] = [kind, base64.b64encode(data).decode()]

    with tempfile.TemporaryDirectory() as tmp:
        for n in range(1, cameras + 1):
            for source, target, more in ((f"live_{n}.mp4", "v.mp4", ["-c:v", "libx264", "-preset", "slow", "-crf", "31", "-g", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
                                         (f"camera_{n}.jpg", "p.jpg", ["-q:v", "6", "-frames:v", "1"])):
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(out / source), "-vf", f"scale={a.width}:-2", *more, f"{tmp}/{target}"], check=True)
                add(source, "video/mp4" if target == "v.mp4" else "image/jpeg", Path(tmp, target).read_bytes())
    for name, kind in (("floor.jpg", "image/jpeg"), ("heat.png", "image/png"), ("occupancy.csv", "text/csv"), ("wms_differences.csv", "text/csv")):
        if (out / name).exists():
            add(name, kind, (out / name).read_bytes())

    # half of the 3D points are enough here
    cloud = (out / "cloud.js").read_text()
    n, unit, raw = int(re.search(r"n: (\d+)", cloud)[1]), re.search(r"unit: ([\d.]+)", cloud)[1], base64.b64decode(re.search(r'data: "([^"]+)"', cloud)[1])
    keep = np.sort(np.random.default_rng(0).choice(n, n // 2, replace=False))
    xyz, rgb = np.frombuffer(raw[: 6 * n], np.int16).reshape(-1, 3)[keep], np.frombuffer(raw[6 * n:], np.uint8).reshape(-1, 3)[keep]
    cloud = f'const CLOUD = {{n: {len(keep)}, unit: {unit}, data: "{base64.b64encode(xyz.tobytes() + rgb.tobytes()).decode()}"}};'

    inline = {'<script src="result.js"></script>': f"<script>window.FILES = {json.dumps(files)};\n{result}</script>",
              '<script src="cloud.js"></script>': f"<script>{cloud}</script>"}
    for old, new in inline.items():
        if page.count(old) != 1:
            raise SystemExit(f"the page no longer contains {old}")
        body = new[len("<script>"):-len("</script>")].replace("</", "<\\/")  # text from the data must not end the script
        page = page.replace(old, f"<script>{body}</script>")
    to = Path(a.to)
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text(page)
    print(f"{to}: {to.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
