# Storage check from fixed cameras (CCTV)

Answers one question per storage location: is it full, empty, or can the camera not tell? People are blurred.

```bash
bash scripts/run_cctv.sh      # needs ffmpeg; downloads the demo videos and models once, then opens the result
```

![demo](../docs/cctv_demo.gif)

Results in `out/cctv/<site>/`:

- `index.html`: the dashboard. One clock runs the four cameras, the floor map and the numbers together; also aisles, alerts, stock, 3D model, system check and a search (forklift, aisle, location, article). "Live view" plays the recorded clip, and the bar at the bottom shows the time in that clip
- `occupancy.csv`: one row per location, with its status and its place in meters
- `wms_differences.csv`: where the cameras and the warehouse system disagree
- `demo.mp4`, `demo.gif`: four cameras next to the shared floor plan
- `map.ply`: the 3D points; blurred videos and people-free stills

## How it works

1. **`detect.py`** finds people five times per second (YOLOX), in the whole picture and in enlarged parts.
2. **`silhouettes.py`** cuts out their exact shape (SAM 2.1).
3. **`flow.py`** connects the outlines from frame to frame with optical flow, so they move with the people instead of being cut out anew five times per second. It also links the boxes of the same person within one camera. `track.py` uses the same function for the forklift, so every moving outline is made this way.
4. **`process.py`**
   - blurs people inside their shape. Every block of pixels is averaged into one value, so a head is only 3 to 5 blocks wide: you see a person, not who. Anything else that moves is blurred lightly too, in case the detector missed somebody behind a rack,
   - builds a still image without people: the median of each pixel over the times nobody was there,
   - judges each marked location on that image by comparing it with short descriptions such as "a wrapped pallet of boxes" and "an empty concrete floor" (CLIP, `occupancy.py`). Unclear cases become "check",
   - outlines the goods (SAM 2.1) and flags locations that changed during the video.
5. **`site_map.py`** puts everything on one floor plan and into one 3D view. The calibration says where each camera hangs. Racks are drawn from their measured position, and goods are placed on the rack front where the rays through their pixels meet it (`racks.py`), so no depth has to be guessed there. Estimated depth (Depth Anything V2, `depth.py`) is only used close to the floor, where the visible floor fixes the scale.
6. **`track.py`** finds people and the forklift on that plan. The camera with the closest, clearest view has the most weight. A person keeps one dot: the four cameras agree on who is who, by place only, without names, numbers or looks. Out of view, the dot waits at the last place as a ring, for up to 30 seconds. The forklift is followed, its position tells the other cameras what to cut out, and outlines that do not match what moves are rejected. Light and shadow outside its real size are cut off, and the driver belongs to its outline. Also makes the heat map.
7. **`report.py`** compares with the warehouse system, checks the aisles and says which aisle the forklift was in, and when.
8. **`demo.py`** renders the camera videos for the dashboard, the demo video and the GIF.

`export_page.py` packs the finished dashboard into one HTML file for sharing (`docs/index.html`).

`sites/<site>.json` holds the rough outline of each location per camera, drawn by hand once. `plan` holds racks, aisles and the width a vehicle needs, in meters. `blocked` marks what a camera cannot see; `privacy_zones` are always blurred strongly.

## Results on Warehouse_026 (4 cameras, 1 minute)

- **Privacy:** in the 437 heads that Apple's detector finds in the original videos, a median of 16 to 33% of the fine detail is left, at most 51% (`check_privacy.swift`, `check_blur.py`). Clothes, build and way of walking stay visible, so colleagues may still recognize each other. Look through a video before publishing it.
- **Floor areas:** bare floor and goods are clearly separated (20 samples).
- **Racks:** "full" works on the clearly visible slots. **"Empty" is not proven for racks:** no slot in these videos is completely empty.
- **Changes:** none found; no goods are put away during this minute.
- **Floor plan:** floor heights are right to about 3 cm, rack feet seen by different cameras agree to about 20 cm. Only marked locations are drawn, so a gap in the 3D view is not always empty. Goods behind other goods are missing, and the depth of a pallet is assumed (1 m).
- **Aisles:** one alert, a pallet that leaves about 1.6 m in Aisle 1. The needed width of 2.0 m and the aisle numbers are ours. Only goods at marked places count as standing in the way; something new elsewhere on the floor is not reported yet.
- **Heat map:** one minute is far too short to say anything about the warehouse. It shows the function.
- **People:** the number on the map is right for the whole minute (4 people, counted by hand, the driver not included) and never changes; before, it changed 64 times. After second 30, when they walk out of view of the cameras, up to three of them are shown as rings most of the time. This was tuned on this one video, so expect to check it on others. Two people who leave at the same spot may be swapped; the number stays right.
- **Outlines:** the size of an outline used to change by about 25% from picture to picture without reason; now it is 6% for people and 2% for the forklift. For a moment around second 38, the forklift's outline in camera 2 still includes a box behind it.
- **Forklift:** one at a time. More than one moving vehicle stops with a message.

The limits between full and empty were set on this same site. Expect to check them again for another warehouse.

## Comparing with a warehouse management system

```bash
WMS=export.csv bash scripts/run_cctv.sh
```

The file needs the columns `location` and `occupied` (yes or no); `article` and `quantity` are optional. Location names must match those in `sites/<site>.json`. Without a file, `sites/warehouse_026_wms_demo.csv` is used. **That data is made up**, with five planted differences, and the page says so.

| Result | Meaning |
|---|---|
| booked, but not there | system: occupied, camera: empty |
| there, but not booked | system: empty, camera: goods |
| not in the system | goods in an area the system does not know, such as a pallet in an aisle |
| not confirmed | the camera cannot tell; never counted as a difference |

## Speed

Per camera picture (1920x1080) with people in it, on an Apple M4, processor only:

| Step | Time |
|---|---|
| find people, whole picture and 6 enlarged parts | 0.82 s |
| cut out shapes with SAM 2.1 | 0.65 s |
| blur | 0.04 s |
| **together** | **1.5 s** |
| full or empty, per location, only needed now and then | 0.05 s |

Four cameras at five pictures per second would need 20 pictures per second; this does 0.7. So it works on recordings, not live. The models do not use a graphics card yet.

To compare computers, run `build/vision-venv/bin/python cctv/benchmark.py --name <computer>` on each, collect the files in `benchmarks/`, then run it with `--compare`.

## What it does not do

- It sees *that* goods are there, not *which* goods or how many.
- It does not identify anybody. Following staff on camera still needs a legal basis, and in Germany usually the works council.
- The comparison works by location: booked as occupied or not. It cannot tell a wrong article or quantity.

## Sources

- Videos: NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, [CC BY 4.0](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces). Changed: people and moving objects blurred, outlines added. Name this source wherever the pictures are shown.
- YOLOX, SAM 2.1 and Depth Anything V2 **Small** (Apache 2.0; the larger Depth Anything models are non-commercial), CLIP ViT-B/16 (MIT).
