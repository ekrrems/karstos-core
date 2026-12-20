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

`sites/<site>.json` holds the rough outline of each location per camera, drawn by hand once. `plan` holds racks, aisles and the width a vehicle needs, in meters, also measured by hand. `blocked` marks what a camera cannot see; `privacy_zones` are always blurred strongly. Without them, `layout.py` finds racks, aisles and shelf places itself (`FIND=1 bash scripts/run_cctv.sh` does this for Warehouse_026, ignoring its hand-drawn plan).

## Racks found automatically (`layout.py`)

1. **Floor in each picture:** where people stood there is floor. From their feet, the floor is grown over the people-free still until the color changes (`TOL`; larger steps leak into the lowest shelves).
2. **Free floor on the plan:** the calibration says where each floor pixel lies, exactly, without estimated depth. Only floor close enough to be placed well is used: about 16 m for a camera 3 m up, about 30 m for one 6 to 7 m up with a narrow lens.
3. **Aisles:** free floor that belongs to a straight run of at least 4 m and is at least 1.2 m wide.
4. **Racks:** beside the long sides of an aisle, the blocked floor up to the next free floor behind it, at most 2.5 m deep and at least two bays long. Floor that is only hidden (no camera saw it) also looks blocked, so the camera facing the rack front best has to see shelving there (CLIP, "a warehouse rack with boxes" against "an empty floor").
5. **Shelf places:** each rack front a camera looks at, split into bays (2.5 m) and levels (shelves assumed at 1.6 and 3.1 m), unless another rack is in the way. They are judged like hand-drawn places.

On Warehouse_026, compared with the hand-measured plan:

| | Found | By hand |
|---|---|---|
| North-west rack | x −13.3 to −8.4, y −0.1 to 2.4 m | x −13.4 to −8.4, y −0.1 to 2.35 m |
| North-east rack | x −5.1 to 0.4, y 0.2 to 2.7 m | x −5.4 to −0.6, y 0.25 to 2.35 m |
| South-west rack | x −13.3 to −7.7, y −5.1 to −2.6 m | x −12.9 to −8.2, y −4.75 to −2.6 m |
| South-east rack | x −4.6 to 0.4, y −4.7 to −2.2 m | x −5.1 to −0.4, y −4.72 to −2.5 m |
| North-south aisle | x −7.7 to −5.1 m | x −8.2 to −5.2 m |
| East-west aisle | y −2.0 to −0.2 m | y −2.5 to 0.0 m |

It also finds a short corridor south of the south-east rack that the hand plan leaves out. Limits: it needs people walking in the aisles, it assumes racks along the plan's axes, shelf heights and bays are guesses, and floor places (pallets standing in an aisle) are not found yet, so there are no aisle alerts on found plans. Without a floor estimate from bare floor marked by hand, the floor height is right to about 4 to 7 cm instead of 3.

On Warehouse_022 (narrow aisles, cameras 6 to 7.5 m up), drawn on the dataset's own top view: the found racks lie on the six real rack rows where the cameras see them, but only the parts in view (the rows are longer), and three short pieces stand across rack ends where there is free floor. These are the places to correct by hand.

## Other sites

```bash
bash scripts/test_clips.sh                     # all four; or name one, e.g. Warehouse_017
build/vision-venv/bin/python cctv/test_clips.py --score    # print the scores again
bash scripts/test_clips.sh --delete            # remove the clips and results
```

`test_clips.py` downloads the first minute of four more sites from the same dataset, runs all eight steps and writes a dashboard to `out/test_clips/<site>/index.html`. The three simulated sites come with the true position of every person and vehicle. It then measures:

- **found / wrong dots:** share of the true people that have a dot within 1 m, and share of dots with nobody there. A person sitting on a vehicle is its driver and belongs to the vehicle, as on the map,
- **error:** median distance between a dot and the true position,
- **dot changes person:** how often a dot jumps from one person to another,
- **jitter and jumps:** how much the outlines change in size without reason,
- **vehicle error:** distance between the forklift dot and the true moving vehicle.

| Site | What is special |
|---|---|
| Warehouse_017 | simulated, open loading dock, a forklift with driver and a walking person, 3 cameras |
| Warehouse_022 | simulated, narrow aisles between tall racks, 4 cameras high up |
| Warehouse_012 | simulated, open and crowded hall, people among walking robots, 4 of its 8 cameras |
| Warehouse_027 | real, office building with a hall and narrow aisles, many people standing, 7 cameras, no true positions |

Results so far (first minute):

| | Warehouse_017 (dock) | Warehouse_022 (narrow aisles) |
|---|---|---|
| true people | 1 | 3 to 12 |
| found | 100% | 53% |
| wrong dots | 0% | 1% |
| error | 0.23 m | 0.13 m |
| dot changes person | 0 | 4 |
| outline jitter, people | 7% | 6% |
| forklift found, median error | 84%, 0.84 m | no vehicle |

On Warehouse_022 the people that are missed are mostly far away in long aisles, where several people overlap and their feet are hidden, or they walk between the views. The cameras there hang 6 to 7.5 m high with a narrow lens, so people are placed out to about 25 m from them instead of 13 m (`reach()` in `track.py`); this raised "found" from 29 to 53% without more wrong dots. On Warehouse_017 the forklift dot sits toward the camera by about 0.8 m, and drifts at the far corner.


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
- **Forklift:** one at a time. With more than one moving vehicle, only the one seen longest is outlined and shown.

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

Four cameras at five pictures per second would need 20 pictures per second; this does 0.7. So it works on recordings, not live: a one-minute clip with three cameras takes about 45 minutes. The models do not use a graphics card yet. The way to live speed: cut out shapes about once per second and let the optical flow carry them in between, search fewer enlarged parts, and run the models on the graphics chip (CoreML on a Mac, CUDA on NVIDIA).

To compare computers, run `build/vision-venv/bin/python cctv/benchmark.py --name <computer>` on each, collect the files in `benchmarks/`, then run it with `--compare`.

## What it does not do

- It sees *that* goods are there, not *which* goods or how many.
- It does not identify anybody. Following staff on camera still needs a legal basis, and in Germany usually the works council.
- The comparison works by location: booked as occupied or not. It cannot tell a wrong article or quantity.

## Sources

- Videos: NVIDIA PhysicalAI-SmartSpaces, [CC BY 4.0](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), part `MTMC_Tracking_2026`: `test/Warehouse_026` (main site), `val/Warehouse_022`, `train/Warehouse_017`, `train/Warehouse_012` and `test/Warehouse_027` (other sites), first minute each, with calibration and true positions. Changed: people and moving objects blurred, outlines added. Name this source wherever the pictures are shown.
- Finished pages in `docs/`: `index.html` (Warehouse_026, hand-drawn plan), `warehouse_026_found.html`, `warehouse_022.html` and `warehouse_017.html` (racks found automatically), made with `export_page.py`.
- YOLOX, SAM 2.1 and Depth Anything V2 **Small** (Apache 2.0; the larger Depth Anything models are non-commercial), CLIP ViT-B/16 (MIT).
