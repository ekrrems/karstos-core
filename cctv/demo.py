"""Step 7: the videos for the dashboard, and a demo video and GIF. Four blurred cameras next to the shared floor plan. People are neither named nor followed."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np


FPS = 10
W, H, HEAD, FOOT = 1920, 880, 72, 66
TILE = (656, 369)
LIVE = (1280, 720)  # one video per camera for the dashboard
PLAN = (600, 742)
INK, PAPER, ORANGE = (26, 23, 21), (236, 238, 236), (31, 90, 255)  # BGR, the logo's colors
PERSON = (184, 87, 0)
ALARM = (14, 32, 179)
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
    def __init__(self, out):
        self.out = out
        self.result = json.loads((out / "result.js").read_text()[len("const RESULT = "):].rstrip().rstrip(";"))
        t = json.loads((out / "tracks.json").read_text())
        self.rate, self.people, self.cars = t["looks_per_second"], t["people"], t["vehicles"]
        load = lambda p: {int(i): z[i] for z in [np.load(p)] for i in z.files}
        self.shapes = [load(p) for p in sorted((out / "cache").glob("silhouettes_*.npz"))]
        self.car_shapes = [load(p) for p in sorted((out / "cache").glob("vehicles_*.npz"))]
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
                if l["plan"] and l["level"] == "Floor" and l["status"] != "empty" and l.get("leads", True):
                    cv2.fillPoly(soft, [np.array([self.xy(p) for p in l["plan"]])], INK, cv2.LINE_AA)
        img = cv2.addWeighted(soft, 0.45, img, 0.55, 0)
        for a in self.result["layout"]["aisles"]:
            p = self.xy((a["x"][0] + 0.25 * (a["x"][1] - a["x"][0]), np.mean(a["y"])) if a["along"] == "x" else (np.mean(a["x"]), a["y"][0] + 0.6 * (a["y"][1] - a["y"][0])))
            cv2.rectangle(img, self.xy((a["x"][0], a["y"][1])), self.xy((a["x"][1], a["y"][0])), PERSON, 1, cv2.LINE_AA)
            if a["name"].startswith("Aisle"):
                text(img, a["name"], p, 17, INK, 700, True)
        for o in self.result["aisles"]:
            if o["blocked"]:
                (x0, y0), (x1, y1) = self.xy((o["box"][0], o["box"][3])), self.xy((o["box"][1], o["box"][2]))
                cv2.rectangle(img, (x0, y0), (x1, y1), ALARM, 3, cv2.LINE_AA)
                tag(img, f"{o['free']:.1f} m left", (x0 + x1) / 2, y1 + 26, ALARM)
        for c in self.result["cameras"]:
            p = self.xy(c["position"])
            cv2.circle(img, p, 13, INK, -1, cv2.LINE_AA)
            text(img, str(c["number"]), p, 15, (255, 255, 255), 700, True)
        return img

    def car_at(self, k, t):
        i = t - k["start"]
        if not 0 <= i <= len(k["path"]) - 1:
            return None
        a, b = int(i), min(int(i) + 1, len(k["path"]) - 1)
        return np.array(k["path"][a]) * (1 - (i - a)) + np.array(k["path"][b]) * (i - a)

    def car_name(self, t):
        """Where the forklift is right now, in words, or None."""
        for v in self.result["vehicles"]:
            for s in v["visits"]:
                if s["from"] <= t / self.rate < s["to"]:
                    return f"{v['name']}, {s['aisle']}"
        return None

    def map_panel(self, t):
        img = self.plan.copy()
        cars = [(k, self.car_at(k, t)) for k in self.cars]
        for k, p in cars:
            trail = [self.car_at(k, u) for u in np.arange(t - 6 * self.rate, t + 0.01, 0.5)]
            for n, (a, b) in enumerate(zip(trail, trail[1:])):
                if a is not None and b is not None and p is not None:
                    f = n / len(trail)
                    cv2.line(img, self.xy(a), self.xy(b), tuple(int(255 * (1 - f) + c * f) for c in ORANGE), 4, cv2.LINE_AA)
        look = min(int(t), len(self.people) - 1)
        here, after = self.people[look], self.people[min(look + 1, len(self.people) - 1)]
        for p in here:
            near = [q for q in after if np.hypot(q[0] - p[0], q[1] - p[1]) < 0.6]
            q = self.xy(np.average([p, near[0]], 0, [1 - (t - look), t - look]) if near else p)
            cv2.circle(img, q, 12, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, q, 9, PERSON, -1, cv2.LINE_AA)
        for k, p in cars:
            if p is not None:
                q = self.xy(p)
                cv2.circle(img, q, 20, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, q, 17, ORANGE, -1, cv2.LINE_AA)
                tag(img, self.car_name(t) or "Forklift", q[0], q[1] - 20, ORANGE)
        return img, len(here), sum(p is not None for _, p in cars)

    # ---------- cameras ----------
    def shape(self, store, t, w, h):
        """Shape at look t, or both neighbors together in between."""
        a = int(np.floor(t))
        found = [store[i] > 0 for i in ({a, a + 1} if t > a else {a}) if i in store]
        if not found:
            return None
        return cv2.resize(np.any(found, 0).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127

    def camera_panel(self, n, frame, t, size=TILE, name=True):
        cam = self.result["cameras"][n]
        h, w = frame.shape[:2]
        people = self.shape({i // self.step: s for i, s in self.shapes[n].items()}, t, w, h)
        car = self.shape(self.car_shapes[n], t, w, h)
        tint, mark = frame.copy(), None
        if people is not None:
            tint[people] = PERSON
        if car is not None:
            if people is not None:
                car &= ~people
            tint[car] = ORANGE
        out = cv2.addWeighted(tint, 0.3, frame, 0.7, 0)
        for s, thick in ((people, 2), (car, 2)):
            if s is not None:
                edges, _ = cv2.findContours(s.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                edges = [e for e in edges if cv2.contourArea(e) > 60]
                cv2.drawContours(out, edges, -1, (255, 255, 255), thick, cv2.LINE_AA)
                if s is car and edges:
                    x, y, bw, _ = cv2.boundingRect(max(edges, key=cv2.contourArea))
                    mark = (x + bw / 2, y)
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
        if mark and name:
            tag(out, self.car_name(t) or "Forklift", mark[0] * size[0] / w, mark[1] * size[0] / w - 3, ORANGE)
        if name:
            cv2.rectangle(out, (0, 0), (92, 26), INK, -1)
            text(out, cam["name"], (9, 19), 16, PAPER, 700)
        return out


def part(path):
    """Where a file is written until it is complete."""
    return path.with_name(f"{path.stem}.{os.getpid()}.part{path.suffix}")


def writer(path, w, h, quality, *more):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-crf", str(quality), *more, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part(path))],
                            stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gif", nargs=2, type=float, default=[30, 44], metavar=("FROM", "TO"), help="seconds")
    a = ap.parse_args()
    out = Path(a.out)
    s = Scene(out)
    caps = [cv2.VideoCapture(str(out / f"camera_{c['number']}.mp4")) for c in s.result["cameras"]]
    target = out / "demo.mp4"
    enc = writer(target, W, H, 21)
    targets = [out / f"live_{c['number']}.mp4" for c in s.result["cameras"]]
    live = [writer(p, *LIVE, 26, "-g", str(FPS)) for p in targets]
    n = 0
    status = [l["status"] for c in s.result["cameras"] for l in c["locations"] if l["kind"] == "rack"]
    while True:
        frames = [c.read() for c in caps]
        if not all(ok for ok, _ in frames):
            break
        t = n / FPS * s.rate
        img = np.full((H, W, 3), INK, np.uint8)
        for i, (_, f) in enumerate(frames):
            x, y = (i % 2) * (TILE[0] + 4), HEAD + (i // 2) * (TILE[1] + 4)
            img[y:y + TILE[1], x:x + TILE[0]] = s.camera_panel(i, f, t)
            live[i].stdin.write(s.camera_panel(i, f, t, LIVE, False).tobytes())
        panel, people, cars = s.map_panel(t)
        x = 2 * TILE[0] + 8
        img[HEAD:HEAD + PLAN[1], x:x + PLAN[0]] = panel
        logo(img, 4, 4, 64)
        text(img, "Karstos Robotics", (82, 46), 30, PAPER, 700)
        counts = f"{people} {'person' if people == 1 else 'people'} in view" + (f"    {s.car_name(t) or 'Forklift'}" if cars else "")
        text(img, counts, (560, 46), 26, PAPER, 600)
        text(img, f"{status.count('full')} of {len(status)} shelf places full", (1080, 46), 26, PAPER, 600)
        text(img, f"{n / FPS:04.1f} s", (W - 110, 46), 26, PAPER, 600)
        y = H - 24
        text(img, "One floor plan from four fixed cameras. People are blurred, not numbered and not followed.", (16, y), 18, PAPER)
        credit = "Video: NVIDIA PhysicalAI-SmartSpaces, CC BY 4.0, modified"
        (_, _, w, _) = cv2.getTextSize((0, 0), credit, (0, 0), FONT, 16, 500)
        text(img, credit, (W - w - 16, y), 16, PAPER)
        enc.stdin.write(img.tobytes())
        n += 1
    for e in (enc, *live):
        e.stdin.close()
        if e.wait():
            raise RuntimeError("ffmpeg failed")
    if not n:
        raise RuntimeError("the camera videos cannot be read")
    for p in (target, *targets):
        part(p).replace(p)
    start, end = a.gif
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(end - start), "-i", str(target), "-vf",
                    "fps=7,scale=1120:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    str(part(out / "demo.gif"))], check=True)
    part(out / "demo.gif").replace(out / "demo.gif")
    print(f"demo.mp4: {n / FPS:.0f} s, {target.stat().st_size / 1e6:.1f} MB; demo.gif: {(out / 'demo.gif').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
