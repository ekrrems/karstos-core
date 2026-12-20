"""Step 5: compare with the warehouse management system, check the aisles, write the page data and the tables."""
import argparse
import csv
import json
import shutil
from pathlib import Path

YES, NO = {"yes", "full", "occupied", "1", "true", "ja", "belegt"}, {"no", "empty", "free", "0", "false", "nein", "leer"}


def read_wms(path):
    """Columns: location, occupied (yes/no), article and quantity (optional). Lines starting with # are comments."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows or not {"location", "occupied"} <= set(rows[0]):
        raise SystemExit(f"{path}: needs the columns location and occupied")
    out = {}
    for n, r in enumerate(rows, 2):
        word = (r["occupied"] or "").strip().lower()
        if word not in YES | NO:
            raise SystemExit(f"{path}: cannot read '{r['occupied']}' for location {r['location']} (use yes or no)")
        out[r["location"].strip()] = {"occupied": word in YES, "article": (r.get("article") or "").strip(), "quantity": (r.get("quantity") or "").strip()}
    return out


def compare(locations, wms):
    """One result per location known to either side."""
    out, seen = [], {l["id"]: l for l in locations}
    for l in locations:
        w = wms.get(l["id"])
        what = f"{w['quantity']} x {w['article']}" if w and w["article"] and w["quantity"] else (w or {}).get("article", "")
        if w is None:
            # goods in an area the system does not manage are worth a look, an empty one is not
            if l["status"] != "full" or not l.get("leads", True):
                continue
            kind, note = "unknown", "Goods are standing here, but the system has no such location"
        elif l["status"] in ("check", "hidden"):
            kind, note = "unsure", "The camera cannot confirm it"
        elif w["occupied"] and l["status"] == "empty":
            kind, note = "missing", f"System: {what or 'occupied'}. Camera: nothing there"
        elif not w["occupied"] and l["status"] == "full":
            kind, note = "unbooked", "System: empty. Camera: goods are there"
        else:
            kind, note = "ok", "Both agree"
        out.append({"id": l["id"], "kind": kind, "note": note, "camera": l["status"], "system": None if w is None else "full" if w["occupied"] else "empty", "article": what})
    out += [{"id": i, "kind": "unsure", "note": "No camera covers this location", "camera": "none", "system": "full" if w["occupied"] else "empty", "article": w["article"]}
            for i, w in wms.items() if i not in seen]
    return out


def aisles(plan, locations):
    """Goods standing in an aisle and how much room they leave. Goods seen by two cameras count once."""
    out = []
    for l in locations:
        if l["kind"] != "floor" or l["status"] != "full" or not l.get("box") or not l.get("leads", True):
            continue
        x0, x1, y0, y1 = l["box"][:4]
        for a in plan["aisles"]:
            ox, oy = min(x1, a["x"][1]) - max(x0, a["x"][0]), min(y1, a["y"][1]) - max(y0, a["y"][0])
            if ox < 0.15 or oy < 0.15:
                continue
            lo, hi, g0, g1 = (*a["x"], x0, x1) if a["along"] == "y" else (*a["y"], y0, y1)
            free = round(max(g0 - lo, hi - g1), 1)
            out.append({"id": l["id"], "aisle": a["name"], "width": round(hi - lo, 1), "free": free,
                        "blocked": free < plan["needed_width"], "box": l["box"]})
    return sorted(out, key=lambda o: o["free"])


def aisle_at(plan, p):
    """Name of the aisle at a place on the floor plan, or None."""
    return next((a["name"] for a in plan["aisles"] if a["x"][0] <= p[0] < a["x"][1] and a["y"][0] <= p[1] < a["y"][1]), None)


def visits(plan, start, path, rate, shortest=0.6):
    """Which aisle was a vehicle in, from when to when? Times in seconds. A stay shorter than `shortest` is only the
    position wavering at a border and counts to the stay before it."""
    runs = []
    for i, p in enumerate(path):
        name = aisle_at(plan, p)
        if runs and runs[-1][0] == name:
            runs[-1][2] = i + 1
        else:
            runs.append([name, i, i + 1])
    out = []
    for name, a, b in runs:
        if out and (name == out[-1][0] or (b - a) / rate < shortest):
            out[-1][2] = b
        else:
            out.append([name, a, b])
    return [{"aisle": n or "outside the aisles", "from": round((start + a) / rate, 1), "to": round((start + b) / rate, 1)} for n, a, b in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wms", help="CSV export; without it the comparison is left out")
    ap.add_argument("--wms-demo", action="store_true", help="say on the page that the WMS data is made up")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    result = json.loads((out / "cache" / "result_map.json").read_text())
    tracks = json.loads((out / "tracks.json").read_text())
    every = [l for c in result["cameras"] for l in c["locations"]]
    seconds = result["cameras"][0]["seconds"]
    result["aisles"] = [dict(o, since=f"the whole video ({seconds:.0f} s)") for o in aisles(result["layout"], every)]
    result["wms"] = {"demo": a.wms_demo, "rows": compare(every, read_wms(a.wms))} if a.wms else None
    for c in result["cameras"]:
        for l in c["locations"]:  # shelves belong to the aisle their camera looks along, goods on the floor to where they stand
            l["aisle"] = c["aisle"] if l["kind"] == "rack" else next((o["aisle"] for o in result["aisles"] if o["id"] == l["id"]), l["middle"] and aisle_at(result["layout"], l["middle"]))
    result["vehicles"] = [{"name": "Forklift", "visits": visits(result["layout"], v["start"], v["path"], tracks["looks_per_second"])} for v in tracks["vehicles"]]
    result["traffic"] = {"seconds": seconds, "most_people": max(map(len, tracks["people"])), "vehicles": len(tracks["vehicles"])}
    result["live"] = {"rate": tracks["looks_per_second"], "people": tracks["people"],  # places only, no link between moments
                      "vehicles": [{"name": "Forklift", "start": v["start"], "path": v["path"], "boxes": v["boxes"]} for v in tracks["vehicles"]]}
    (out / "result.js").write_text("const RESULT = " + json.dumps(result) + ";\n")
    with open(out / "occupancy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["location", "camera", "aisle", "area", "level", "status", "changed_during_video", "hidden_share", "x_m", "y_m", "height_m", "also_seen_as", "reason"])
        for c in result["cameras"]:
            for l in c["locations"]:
                w.writerow([l["id"], c["name"], l["aisle"] or "", l["area"], l["level"], l["status"], l["changed"], l["hidden_share"], *(l["middle"] or ["", "", ""]), " ".join(l["also"]), l["reason"]])
    if result["wms"]:
        with open(out / "wms_differences.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["location", "result", "camera", "system", "article", "note"])
            w.writerows([r["id"], r["kind"], r["camera"], r["system"], r["article"], r["note"]] for r in result["wms"]["rows"] if r["kind"] != "ok")
        kinds = [r["kind"] for r in result["wms"]["rows"]]
        print("WMS:", {k: kinds.count(k) for k in ("ok", "missing", "unbooked", "unknown", "unsure")})
        for r in result["wms"]["rows"]:
            if r["kind"] in ("missing", "unbooked", "unknown"):
                print(f"  {r['id']}: {r['note']}")
    for o in result["aisles"]:
        print(f"{'BLOCKED' if o['blocked'] else 'narrower'}: {o['id']} in {o['aisle']}, {o['free']} of {o['width']} m free")
    for v in result["vehicles"]:
        print(v["name"] + ":", ", ".join(f"{s['aisle']} {s['from']}-{s['to']} s" for s in v["visits"]))
    shutil.copy(Path(__file__).parent / "page" / "index.html", out / "index.html")


if __name__ == "__main__":
    main()
