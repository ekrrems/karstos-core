"""Step 5: a demo video and GIF. Four blurred cameras with everybody marked, next to the shared floor plan."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from depth import Calibration
from track import locate, on_plane

FPS = 10
W, H, HEAD, FOOT = 1920, 880, 72, 66
TILE = (656, 369)
PLAN = (600, 742)
INK, PAPER, ORANGE = (26, 23, 21), (236, 238, 236), (31, 90, 255)  # BGR, the logo's colors
PEOPLE = [(184, 87, 0), (120, 160, 0), (170, 60, 150), (40, 150, 220), (150, 120, 60), (90, 60, 210), (60, 120, 60), (200, 150, 0)]
FONT = cv2.FontFace("sans")


def text(img, s, xy, size, color, weight=500, center=False):
    if center:
        (x0, y0, w, h) = cv2.getTextSize((0, 0), s, (0, 0), FONT, size, weight)
        xy = (int(xy[0] - w / 2), int(xy[1] + h / 2))
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), color, FONT, size, weight)


def tag(img, s, x, y, color):
    (_, _, w, h) = cv2.getTextSize((0, 0), s, (0, 0), FONT, 15, 700)
    x = int(np.clip(x - w / 2 - 6, 0, img.shape[1] - w - 12))
    y = int(np.clip(y - 22, 0, img.shape[0] - 22))
    cv2.rectangle(img, (x, y), (x + w + 12, y + 21), color, -1)
    text(img, s, (x + 6, y + 16), 15, (255, 255, 255), 700)


def logo(img, x, y, size):
    k = size / 200
    q = lambda a, b: (int(x + (a - 100) * k), int(y + (b - 98) * k))
    bar = lambda a, b, c, d, col: cv2.rectangle(img, q(a, b), q(c, d), col, -1, cv2.LINE_AA)
    bar(129.6, 113, 138.4, 283, PAPER)
    for top in (153.3, 193.5, 233.6):
        bar(130, top, 204.4, top + 8.7, PAPER)
    cv2.polylines(img, [np.array([q(268.4, 113.5), q(199, 198), q(268.7, 282.5)])], False, PAPER, max(2, round(8.2 * k)), cv2.LINE_AA)
    bar(156, 168.5, 192.7, 191.5, ORANGE)


class Scene:
    def __init__(self, out, calibration):
        self.out = out
        self.result = json.loads((out / "result.js").read_text()[len("const RESULT = "):].rstrip().rstrip(";"))
        self.cals = [Calibration(s) for s in json.loads(Path(calibration).read_text())["sensors"]]
        t = json.loads((out / "tracks.json").read_text())
        self.rate, self.tracks = t["looks_per_second"], t["tracks"]
        people = 0
        for k in self.tracks:
            k["path"] = np.array(k["path"])
            k["boxes"] = {int(a): b for a, b in k["boxes"].items()}
            if k["kind"] == "person":
                k["color"], k["name"], k["number"] = PEOPLE[people % len(PEOPLE)], f"Person {people + 1}", str(people + 1)
                people += 1
            else:
                k["color"], k["name"] = ORANGE, "Forklift"
        load = lambda p: {int(i): z[i] for z in [np.load(p)] for i in z.files}
        self.shapes = [load(p) for p in sorted((out / "cache").glob("silhouettes_*.npz"))]
        self.cars = [load(p) for p in sorted((out / "cache").glob("vehicles_*.npz"))]
        self.step = 6  # video frames per look (30 fps, 5 looks per second)
        self.plan = self.draw_plan()

    # ---------- floor plan ----------
    def xy(self, p):
        return int(PLAN[0] / 2 + (p[0] - self.mid[0]) * self.scale), int(PLAN[1] / 2 - (p[1] - self.mid[1]) * self.scale)

    def draw_plan(self):
        m, floor = self.result["map"], cv2.imread(str(self.out / "floor.jpg"))
        self.mid = ((m["x0"] + m["x1"]) / 2, (m["y0"] + m["y1"]) / 2)
        self.scale = min(PLAN[0] / (m["x1"] - m["x0"]), PLAN[1] / (m["y1"] - m["y0"]))
        img = np.full((PLAN[1], PLAN[0], 3), 255, np.uint8)
        w, h = round((m["x1"] - m["x0"]) * self.scale), round((m["y1"] - m["y0"]) * self.scale)
        x, y = self.xy((m["x0"], m["y1"]))
        img[y:y + h, x:x + w] = cv2.resize(floor, (w, h), interpolation=cv2.INTER_AREA)[: PLAN[1] - y, : PLAN[0] - x]
        soft = img.copy()
        for c in self.result["cameras"]:
            a, v = c["heading"], c["half_view"]
            fan = [c["position"][:2]] + [[c["position"][0] + 3.5 * np.cos(a + k * v), c["position"][1] + 3.5 * np.sin(a + k * v)]
                                         for k in np.linspace(-1, 1, 9)]
            cv2.fillPoly(soft, [np.array([self.xy(p) for p in fan])], (200, 120, 40), cv2.LINE_AA)
        img = cv2.addWeighted(soft, 0.16, img, 0.84, 0)
        soft = img.copy()
        for c in self.result["cameras"]:
            for l in c["locations"]:
                if l["plan"] and l["level"] == "Floor" and l["status"] != "empty":
                    cv2.fillPoly(soft, [np.array([self.xy(p) for p in l["plan"]])], INK, cv2.LINE_AA)
        img = cv2.addWeighted(soft, 0.45, img, 0.55, 0)
        for c in self.result["cameras"]:
            p = self.xy(c["position"])
            cv2.circle(img, p, 13, INK, -1, cv2.LINE_AA)
            text(img, str(c["number"]), p, 15, (255, 255, 255), 700, True)
        return img

    def where(self, k, t):
        """Position on the floor at look t (may lie between two looks)."""
        i = t - k["start"]
        if not 0 <= i <= len(k["path"]) - 1:
            return None
        a = int(i)
        b = min(a + 1, len(k["path"]) - 1)
        return k["path"][a] * (1 - (i - a)) + k["path"][b] * (i - a)

    def map_panel(self, t):
        img = self.plan.copy()
        now = [(k, self.where(k, t)) for k in self.tracks]
        for k, p in now:
            trail = [self.where(k, u) for u in np.arange(t - 6 * self.rate, t + 0.01, 0.5)]
            for n, (a, b) in enumerate(zip(trail, trail[1:])):
                if a is not None and b is not None and p is not None:
                    f = n / len(trail)
                    cv2.line(img, self.xy(a), self.xy(b), tuple(int(255 * (1 - f) + c * f) for c in k["color"]), 4, cv2.LINE_AA)
        for k, p in now:
            if p is None:
                continue
            q = self.xy(p)
            r = 13 if k["kind"] == "person" else 17
            cv2.circle(img, q, r + 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, q, r, k["color"], -1, cv2.LINE_AA)
            if k["kind"] == "person":
                text(img, k["number"], q, 16, (255, 255, 255), 700, True)
            else:
                tag(img, k["name"], q[0], q[1] - r - 3, k["color"])
        return img, [k for k, p in now if p is not None]

    # ---------- cameras ----------
    def box_at(self, k, cam, t):
        """Box in one camera at look t, blended between the looks around it."""
        key = str(cam)
        a, b = int(np.floor(t)), int(np.floor(t)) + 1
        p, q = (k["boxes"].get(i, {}).get(key) for i in (a, b))
        if p and q and t > a:
            return np.array(p) * (b - t) + np.array(q) * (t - a), a, np.array(p)
        return (np.array(p, float), a, np.array(p)) if p else (None, None, None)

    def camera_panel(self, n, frame, t):
        cam = self.result["cameras"][n]
        h, w = frame.shape[:2]
        z = w / cam["width"]
        tint, marks = frame.copy(), []
        for k in self.tracks:
            box, look, at_look = self.box_at(k, cam["number"], t)
            if box is None:
                continue
            x0, y0, x1, y1 = (box * z).astype(int)
            x0, y0 = max(0, x0 - 4), max(0, y0 - 4)
            color = k["color"]
            s = (self.shapes if k["kind"] == "person" else self.cars)[n].get(look * self.step)
            if s is None:
                continue
            move = ((box[:2] + box[2:]) - (at_look[:2] + at_look[2:])) / 2 * z
            s = cv2.resize((s > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            area = cv2.warpAffine(s, np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (w, h))
            inside = np.zeros_like(area)
            inside[y0:y1 + 4, x0:x1 + 4] = area[y0:y1 + 4, x0:x1 + 4]
            if inside.sum() < 30:
                continue
            tint[inside > 0] = color
            edges, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            marks.append((edges, color, k, (x0 + x1) // 2, y0, box))
        frame = cv2.addWeighted(tint, 0.38, frame, 0.62, 0)
        cal = self.cals[n]
        for edges, color, k, x, y, box in marks:
            foot = locate(cal, box.tolist(), cam["height"])
            if k["kind"] == "person" and foot is not None:  # ring on the floor
                ring = np.array([[foot[0] + 0.4 * np.cos(a), foot[1] + 0.4 * np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 40)])
                u, v, d = cal.project(ring)
                if np.isfinite(d).all():
                    cv2.polylines(frame, [np.stack([u * z, v * z], 1).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            cv2.drawContours(frame, edges, -1, (255, 255, 255), 2, cv2.LINE_AA)
        out = cv2.resize(frame, TILE, interpolation=cv2.INTER_AREA)
        f = TILE[0] / w
        for _, color, k, x, y, _ in marks:
            tag(out, k["name"], x * f, y * f - 3, color)
        cv2.rectangle(out, (0, 0), (92, 26), INK, -1)
        text(out, cam["name"], (9, 19), 16, PAPER, 700)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gif", nargs=2, type=float, default=[30, 44], metavar=("FROM", "TO"), help="seconds")
    a = ap.parse_args()
    out = Path(a.out)
    s = Scene(out, a.calibration)
    caps = [cv2.VideoCapture(str(out / f"camera_{c['number']}.mp4")) for c in s.result["cameras"]]
    target = out / "demo.mp4"
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                            "-i", "-", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
                           stdin=subprocess.PIPE)
    n = 0
    status = [l["status"] for c in s.result["cameras"] for l in c["locations"]]
    while True:
        frames = [c.read() for c in caps]
        if not all(ok for ok, _ in frames):
            break
        t = n / FPS * s.rate
        img = np.full((H, W, 3), INK, np.uint8)
        for i, (_, f) in enumerate(frames):
            x, y = (i % 2) * (TILE[0] + 4), HEAD + (i // 2) * (TILE[1] + 4)
            img[y:y + TILE[1], x:x + TILE[0]] = s.camera_panel(i, f, t)
        panel, here = s.map_panel(t)
        x = 2 * TILE[0] + 8
        img[HEAD:HEAD + PLAN[1], x:x + PLAN[0]] = panel
        logo(img, 4, 4, 64)
        text(img, "Karstos Robotics", (82, 46), 30, PAPER, 700)
        people = sum(k["kind"] == "person" for k in here)
        cars = len(here) - people
        counts = f"{people} {'person' if people == 1 else 'people'}    {cars} forklift{'' if cars == 1 else 's'}"
        text(img, counts, (560, 46), 26, PAPER, 600)
        text(img, f"{status.count('full')} locations full    {status.count('empty')} empty", (960, 46), 26, PAPER, 600)
        text(img, f"{n / FPS:04.1f} s", (W - 110, 46), 26, PAPER, 600)
        y = H - 24
        text(img, "One floor plan from four fixed cameras. People are blurred and only numbered.", (16, y), 18, PAPER)
        credit = "Video: NVIDIA PhysicalAI-SmartSpaces, CC BY 4.0, modified"
        (_, _, w, _) = cv2.getTextSize((0, 0), credit, (0, 0), FONT, 16, 500)
        text(img, credit, (W - w - 16, y), 16, PAPER)
        enc.stdin.write(img.tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    start, end = a.gif
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(end - start), "-i", str(target), "-vf",
                    "fps=7,scale=1120:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    str(out / "demo.gif")], check=True)
    print(f"demo.mp4: {n / FPS:.0f} s, {target.stat().st_size / 1e6:.1f} MB; demo.gif: {(out / 'demo.gif').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
