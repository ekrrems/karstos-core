# Karstos Core

![dashboard from four fixed cameras](docs/cctv_demo.gif)

Karstos turns ordinary camera pictures into a live overview of a warehouse: where goods stand, which aisles are blocked, where the forklift is. It has two parts:

1. **[Real warehouse](#1-real-warehouse):** a dashboard from the fixed cameras a warehouse already has, shown on real video.
2. **[Phone simulation](#2-phone-simulation):** walk a virtual phone through a simulated warehouse and watch the 3D map grow.

**Try it yourself, nothing to install:** open [`docs/index.html`](docs/index.html), click "Download raw file" and open the file in a browser. It is the whole dashboard in one file, playing a recorded one-minute clip:

- drag the bar at the bottom to any moment; the forklift arrives at 00:34
- select a camera to enlarge it, or turn the 3D model
- search for `forklift`, `aisle 4` or a shelf place such as `2-L-F3`

The forklift's outline is still rough in some moments.

More finished dashboards in one file each, opened the same way. Nothing was drawn by hand for these: racks, aisles and shelf places were found automatically.

| Page | Site |
|---|---|
| [`docs/warehouse_022.html`](docs/warehouse_022.html) | narrow aisles between tall racks, 4 cameras high up, 108 shelf places found |
| [`docs/warehouse_017.html`](docs/warehouse_017.html) | open loading dock with a forklift and its driver, 3 cameras, no racks |
| [`docs/warehouse_026_found.html`](docs/warehouse_026_found.html) | the same warehouse as `docs/index.html`, without the hand-drawn plan |

*Demo videos: NVIDIA PhysicalAI-SmartSpaces, CC BY 4.0, modified. People are blurred. The datasets used are listed under [Datasets used](#datasets-used).*

## Install

On a Mac with [Homebrew](https://brew.sh):

```bash
git clone <address of this repository>
cd karstos-core
bash scripts/setup.sh
```

This installs the programs in [`Brewfile`](Brewfile) and the Python packages in [`requirements.txt`](requirements.txt). The C++ libraries are listed in [`conanfile.py`](conanfile.py) and fetched by `scripts/build.sh`. On Linux, `setup.sh` tells you which programs to install yourself; Linux is not tested yet.

## 1. Real warehouse

```bash
bash scripts/run_cctv.sh
```

The first run downloads 1.1 GB of videos and AI models and takes about 30 minutes, later runs about 10. Then the dashboard opens:

- four cameras, the floor map and the key numbers run on one clock; people are blurred and only counted, never identified
- which aisle the forklift is in, and an alert when goods make an aisle too narrow
- every shelf place: full, empty or unclear, compared with an export of the warehouse system (`WMS=export.csv bash scripts/run_cctv.sh`)
- 3D model, heat map and a search

How it works, what it cannot do yet, and measured results: [cctv/README.md](cctv/README.md).

### Other warehouses

```bash
bash scripts/test_clips.sh                  # four more sites, one minute each, about 650 MB
bash scripts/test_clips.sh Warehouse_017    # only one: Warehouse_017, Warehouse_022, Warehouse_012 or Warehouse_027
bash scripts/test_clips.sh --delete         # removes the clips and results again
```

Runs the same steps on an open loading dock, narrow aisles, a crowded hall and a second real site, opens one dashboard per site and prints how well people and vehicles were found. The simulated sites come with the true position of everybody, so the errors are measured, not guessed. Nothing is drawn by hand for these sites: racks, aisles and shelf places are found automatically (see below). About 45 minutes per site; the results stay in `out/test_clips/`.

### Racks found automatically

```bash
FIND=1 bash scripts/run_cctv.sh    # the same warehouse, ignoring the hand-drawn plan: out/cctv/warehouse_026_found
```

Where people walked there is floor. From their feet the floor is grown over each camera's people-free picture, and the calibration places every floor pixel exactly on the floor plan. Straight free corridors become aisles, the blocks beside them racks, and each rack front is split into shelf places. On Warehouse_026 this finds all four racks within 0.1 to 1 m of the hand-measured ones, and 40 shelf places instead of the 43 drawn by hand. Shelf heights and bay widths are assumed. Wrong racks are corrected by writing the plan into `cctv/sites/<site>.json`, which always wins.

## 2. Phone simulation

![live simulator](docs/live.png)

Walk a virtual phone through the simulated warehouse and watch the point cloud being built:

```bash
bash scripts/build.sh                  # once: builds the C++ core
bash scripts/run_live.sh               # opens http://127.0.0.1:8765
bash scripts/run_live.sh --autopilot   # explores by itself from the start
build/Release/karstos_live --headless --seed 42   # no UI: explore, finish, write the results
```

- **Stopping:** close the page. After 5 seconds the simulator saves the walk and ends. It also draws only when something changes, so it needs almost no processor time while you stand still. `--keep-running` keeps it going without a page.
- **Drive:** W/S walk, A/D sidestep, arrow keys turn and tilt. The arrow on the top-down map points to the best unseen area.
- **Autopilot:** walks to unseen areas until none is worth the walk. A movement key takes control back.
- **Hide outliers** (on by default) leaves points out of the view and the PLY that are too uncertain or stand alone. Finish also writes `twin_points_all.ply` with everything. For batch maps: `karstos_map --clean`.
- **Dense model** appears after Finish (`twin_dense.ply`): racks and boxes filled in as planes. On a 700-frame walk: 207,000 points instead of 38,000, 94% within 10 cm of a real surface, uprights covered 67% instead of 17%. For batch maps: `karstos_map --dense`.
- **Save PLY** writes the current cloud; it is also saved every 20 keyframes. **Finish** runs a last optimization and writes everything.
- **Warehouse view:** the whole building with its fixed CCTV cameras, what each one covers and where the phone took its pictures. Click a camera to see its live image. These cameras are for overview only and add nothing to the map (`--cctv N` sets how many).
- Other layouts: `--aisles 3 --bays 8 --levels 4 --seed 5`.

Each run gets its own folder `out/live/<time>/`: the usual map outputs, `explored.png` (the map the autopilot used) and `dataset/` (the recorded walk, which `karstos_map --data` can process again).

How it works: `live.cpp` adds one keyframe per 0.25 m or 12 degrees, matches it with recent and nearby keyframes, checks every match against the VIO motion, and uses the same registration, triangulation and BA as the batch pipeline. `explore.cpp` builds a top-down grid from the phone's own map and picks the next view. Neither reads the simulator's ground truth; "rack faces seen" and "position error" on the page do, for display only.

Autopilot on three layouts (2 aisles, 6 bays, 3 levels; `--headless`), each ending by itself:

| Seed | Walk | Keyframes in map | Rack faces seen | Position error (RMSE) | VIO alone | Faces / levels found |
|---|---|---|---|---|---|---|
| 7 | 221 m | 943/1188 | 84% | 0.018 m | 0.188 m | 4/4, 3/3 |
| 42 | 254 m | 1082/1370 | 90% | 0.011 m | 0.149 m | 4/4, 3/3 |
| 3 | 353 m | 1487/1921 | 91% | 0.014 m | 0.242 m | 4/4, 3/3 |

- What is missed is mostly the lowest (0.3 m) and highest (above 3.5 m) shelf areas.
- Keyframes facing plain walls have too few features and stay out of the map; VIO bridges them.
- The simulated VIO drifts in position only. Real ARKit heading drifts too, which is not tested yet.
- On one recorded 238-keyframe walk, batch `karstos_map` registered only 21 frames: it has no VIO bridging.

## The mapping core

C++ library behind the simulation: several cameras walk (or watch) a warehouse, and the system builds a metric 3D digital twin with camera poses, a colored point cloud, rack faces, aisles and storage levels. It is our own warehouse-specific SfM, built on open-source parts we control (OpenCV, Ceres, Eigen) and packaged with Conan.

![top view](docs/twin_topdown.png)

### What it does

```
camera videos / images  (N moving cameras + optional fixed CCTV, optional phone VIO poses)
        |
  features.cpp   SIFT, time-window pair selection, USAC essential-matrix check, tracks
        |
  sfm.cpp        two-view init -> PnP registration -> triangulation -> local/global BA
        |        + prior gate: rejects PnP poses that jump to the wrong (look-alike) aisle
  bundle.cpp     Ceres BA with 3 residuals:
        |          reprojection  |  Manhattan line n.(R d) = 0  |  VIO camera-center prior
  manhattan.cpp  lines -> interpretation planes -> orthogonal triad (H&Z ch. 8 as a residual)
        |
  twin.cpp       warehouse frame (X = aisle, Z = up), rack faces, aisles, levels, PLY + views
  eval.cpp       accuracy vs ground truth
```

### Results on the synthetic warehouse

Dataset: 2 aisles, 6 bays, 3 levels, 3 moving cameras (left, right, forward-swaying) + 2 fixed CCTV, 260 frames at 640x480. Simulated phone VIO drifts like a random walk (0.102 m RMS).

| Setup | Camera position error | Rotation error (mean) | Rack faces | Levels |
|---|---|---|---|---|
| Raw phone VIO alone | 0.102 m RMSE | | | |
| Plain SfM (no priors, no Manhattan), scale fitted | 0.048 m | 0.14 deg | 4/4 | 3/3 |
| Manhattan only, scale fitted | 0.026 m | 0.12 deg | 4/4 | 3/3 |
| VIO priors only | 0.018 m | 0.12 deg | 4/4 | 3/3 |
| **VIO priors + Manhattan (default)** | **0.019 m** (median 0.014 m) | **0.14 deg** | **4/4** | **3/3** |

- 235/260 frames registered, 30.5k points, 0.35 px mean reprojection error, about 17 s on a 10-core Mac.
- Rack faces are found within 0.15 m on average, measured after aligning the map to ground truth.
- Manhattan constraint: helps position when there are no priors (0.048 m to 0.026 m here). With VIO priors it makes no clear difference. An earlier version of this table showed a 3.5x lower rotation error; that could not be reproduced.
- The 2 fixed CCTV frames are **not** registered: from 3.6 m height looking down a full aisle they share too few matches, and a first version placed them in the wrong aisle (perceptual aliasing). Frames without a prior now need 80+ PnP inliers. CCTV calibration is a next step (see roadmap).

Reproduce with `bash scripts/run_demo.sh`.

![side view](docs/twin_side.png)
![frames](docs/sample_frames.jpg)

### Build

**Conan (pinned, reproducible):**
```bash
pip install conan cmake ninja
bash scripts/build.sh          # conan install + cmake preset + build + unit tests
bash scripts/lock.sh           # once it builds: freeze versions -> commit conan.lock
```
The first build compiles OpenCV/Ceres from source if ConanCenter has no matching binary (15-30 min). If Conan rejects one of the `opencv/*` options in `conanfile.py` for your recipe revision, delete that line.

**Homebrew (quick try, not pinned):**
```bash
bash scripts/build_brew.sh
```

Package check: `conan create .` builds the package and runs `test_package/`.

### Run

```bash
# synthetic warehouse with ground truth
build/Release/karstos_synth --out data/synth --cameras 3 --cctv 2 --aisles 2 --bays 6
GLOG_minloglevel=2 build/Release/karstos_map --data data/synth --out out/full

# your own videos (same-time recordings from several cameras)
bash scripts/video_to_dataset.sh --out data/shelf --fps 2 --hfov 70 cam0=left.mov cam1=right.mov
build/Release/karstos_map --data data/shelf --out out/shelf
```
(`build/` instead of `build/Release/` for the Homebrew build.)

Outputs in `out/<name>/`: `poses.csv`, `twin_points.ply` (open in MeshLab/CloudCompare), `twin_topdown.png`, `twin_side.png`, `twin.yaml` (racks + stats), `report.txt`.

Useful flags: `--no-manhattan`, `--no-priors`, `--prior-sigma 0.15`, `--manhattan-weight 0.5`, `--features 1500`, `--window 1.6`, `--exhaustive`, `--clean`, `--dense`, `--auto-focal`. `KARSTOS_DEBUG=1` prints every registration.

## Speed

Measured on an Apple M4 with 10 cores (`benchmarks/macbook-m4.json`), processor only:

| Job | One frame | Frames per second |
|---|---|---|
| Phone walk, live map (640x480 keyframe) | 92 ms, slowest 533 ms | about 11 |
| Recording to map, 260 frames in 17 s | 66 ms | about 15 |
| Fixed camera, people blurred (1920x1080) | 1516 ms | 0.7 |

Measure another computer with `cctv/benchmark.py --name <computer>`, compare with `--compare`.

## Dataset format (the Karstos frame format)

```
cameras.yaml   id, width, height, fx, fy, cx, cy, k1, k2, p1, p2, k3  (per camera)
frames.csv     frame_id,camera_id,timestamp,image,has_prior,px,py,pz,qw,qx,qy,qz
images/
```
The prior is the camera pose in the world (center + world_from_camera quaternion), e.g. from ARKit. World Z is up. Anything that can write this format (phone app, robot, drone, CCTV export) plugs into the same pipeline.

Real-data notes:
- Intrinsics matter. `video_to_dataset.sh` guesses them from the field of view; calibrate each camera (OpenCV checkerboard) for real use. In a test where one camera's focal length was guessed 14% too short, only about half of the frames registered.
- `--auto-focal` estimates the focal length from the building's own lines (vanishing points). Starting 14% too short on the synthetic data, it brings the map from 144 to 235 of 260 frames and the error from 0.34 m to 0.035 m. It is accurate to about 1%, so leave it off for calibrated cameras (0.019 m becomes 0.035 m).
- Without priors the scale is arbitrary. Metric scale comes from VIO priors (ARKit capture app, next step).

## Layout

```
include/karstos/   types, dataset, geometry, synth, features, manhattan, bundle, sfm, twin, eval, live, explore, clean, dense, focal, report
src/               implementations
apps/              karstos_synth, karstos_map, karstos_eval, karstos_live (page: apps/live/)
tests/             unit tests (ctest)
test_package/      Conan consumer test
scripts/           build, lock, brew build, demo, live simulator, video -> dataset
```

## Roadmap

1. **ARKit capture app**: record frames + metric poses + LiDAR depth straight into this format.
2. **CCTV calibration**: phone walk near each fixed camera, then localize the CCTV frame against the map.
3. **Slot grid**: bays from uprights (x-periodicity) + levels + faces -> addressable `aisle/bay/level/position`.
4. **Pallet/label detection** -> slot table -> WMS comparison report.
5. **GTSAM backend** (custom factors, incremental iSAM2) behind the same `bundle.hpp` interface.

## Datasets used

All camera clips come from [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) (CC BY 4.0), part `MTMC_Tracking_2026`. Only the first minute of each video is used, with the calibration and, where there is one, the true position of every person and vehicle (`ground_truth.json`). The scripts download them; nothing is kept in the repo except the blurred pages in `docs/`.

| Site | Folder | Cameras used | Used by | Size |
|---|---|---|---|---|
| Warehouse_026 | [`test/Warehouse_026`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2026/test/Warehouse_026) | 4 | `scripts/run_cctv.sh`, `docs/index.html`, `docs/warehouse_026_found.html` | 101 MB |
| Warehouse_022 | [`val/Warehouse_022`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2026/val/Warehouse_022) | 0 to 3 | `scripts/test_clips.sh`, `docs/warehouse_022.html` | 106 MB |
| Warehouse_017 | [`train/Warehouse_017`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2026/train/Warehouse_017) | 0 to 2 | `scripts/test_clips.sh`, `docs/warehouse_017.html` | 95 MB |
| Warehouse_012 | [`train/Warehouse_012`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2026/train/Warehouse_012) | 1, 2, 3, 6 | `scripts/test_clips.sh` | 247 MB |
| Warehouse_027 | [`test/Warehouse_027`](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2026/test/Warehouse_027) | 0 to 6 | `scripts/test_clips.sh` (real video, no true positions) | 178 MB |

The models (YOLOX, SAM 2.1, CLIP, Depth Anything V2 Small) are downloaded by `scripts/cctv_setup.sh`; see [cctv/README.md](cctv/README.md#sources). `bash scripts/test_clips.sh --delete` removes the test clips and their results.

## License

Not open source. You may read the code; using it needs a paid license: see [LICENSE](LICENSE). Third-party parts keep their own licenses: see [THIRD_PARTY.md](THIRD_PARTY.md).

### Dependencies of the C++ core

OpenCV (Apache 2.0), Ceres (BSD), Eigen (MPL2, header-only use). All fine for a closed commercial product; keep their notices. SIFT's patent expired in 2020.
