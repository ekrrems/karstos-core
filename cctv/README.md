# Storage check from fixed cameras (CCTV)

Answers one question per storage location: is it full, empty, or can the camera not tell? People are blurred.

```bash
bash scripts/run_cctv.sh      # needs ffmpeg; downloads the demo videos and models once, then opens the result
```

![demo](../docs/cctv_demo.gif)

Results in `out/cctv/<site>/`:

- `index.html`: the page with the floor plan, a 3D view, the movement demo and every camera
- `occupancy.csv`: one row per location, with its status and its place in meters
- `demo.mp4`, `demo.gif`: four cameras next to the shared floor plan
- `map.ply`: the 3D points; blurred videos and people-free stills

## How it works

1. **`detect.py`** finds people five times per second (YOLOX), in the whole picture and in enlarged parts.
2. **`silhouettes.py`** cuts out their exact shape (SAM 2.1).
3. **`process.py`**
   - blurs people inside their shape. Every block of pixels is averaged into one value, so a head is only 3 to 5 blocks wide: you see a person, not who. Anything else that moves is blurred lightly too, in case the detector missed somebody behind a rack,
   - builds a still image without people: the median of each pixel over the times nobody was there,
   - judges each marked location on that image by comparing it with short descriptions such as "a wrapped pallet of boxes" and "an empty concrete floor" (CLIP, `occupancy.py`). Unclear cases become "check",
   - outlines the goods (SAM 2.1) and flags locations that changed during the video.
4. **`site_map.py`** puts everything on one floor plan. The calibration says where each camera hangs; Depth Anything V2 estimates depth; the visible floor fixes the scale (`depth.py`). Points that another camera can see through are dropped.
5. **`track.py`** follows people and vehicles on that floor plan, across cameras. Only positions are compared, never looks.
6. **`demo.py`** renders the demo video and the GIF.

`sites/<site>.json` holds the rough outline of each location per camera, drawn by hand once. `blocked` marks what a camera cannot see; `privacy_zones` are always blurred strongly.

## Results on Warehouse_026 (4 cameras, 1 minute)

- **Privacy:** in the 437 heads that Apple's detector finds in the original videos, a median of 16 to 33% of the fine detail is left, at most 51% (`check_privacy.swift`, `check_blur.py`). Clothes, build and way of walking stay visible, so colleagues may still recognize each other. Look through a video before publishing it.
- **Floor areas:** bare floor and goods are clearly separated (20 samples).
- **Racks:** "full" works on the clearly visible slots. **"Empty" is not proven for racks:** no slot in these videos is completely empty.
- **Changes:** none found; no goods are put away during this minute.
- **Floor plan:** floor heights are right to about 3 cm. Goods in racks are rougher, by some tens of centimeters.
- **Movement:** the same person seen by two cameras is placed 40 cm apart (median). There is no ground truth for who is who. Somebody who is out of sight for a while can come back with a new number, so the highest number is more than the number of people.

The limits between full and empty were set on this same site. Expect to check them again for another warehouse.

## What it does not do

- It sees *that* goods are there, not *which* goods or how many.
- It does not identify anybody. Following staff on camera still needs a legal basis, and in Germany usually the works council.
- No comparison with a warehouse management system yet: that needs a customer's export.

## Sources

- Videos: NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, [CC BY 4.0](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces). Changed: people and moving objects blurred, outlines added. Name this source wherever the pictures are shown.
- YOLOX, SAM 2.1 and Depth Anything V2 **Small** (Apache 2.0; the larger Depth Anything models are non-commercial), CLIP ViT-B/16 (MIT).
