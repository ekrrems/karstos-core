# Storage check from fixed cameras (CCTV)

Answers one question per storage location: is it full, empty, or can the camera not tell? People are blurred.

```bash
bash scripts/run_cctv.sh      # needs ffmpeg; downloads the demo videos and models once, then opens the result
```

Results in `out/cctv/<site>/`: `index.html` (the page), `occupancy.csv` (one row per location), blurred videos and people-free stills.

## How it works

1. **`detect.py`** finds people five times per second (YOLOX), in the whole picture and in enlarged parts.
2. **`process.py`**
   - builds a still image without people: the median of each pixel over the times nobody was there,
   - blurs people and *everything else that moves*, so someone the detector misses (behind a rack, say) is covered too,
   - judges each marked location on the still image by comparing it with short descriptions such as "a wrapped pallet of boxes" and "an empty concrete floor" (CLIP, `occupancy.py`). Unclear cases become "check",
   - compares the first and last third of the video to flag locations that changed.
3. **`sites/<site>.json`** holds the outlines of the locations per camera, drawn by hand once. `blocked` marks what a camera cannot see; `privacy_zones` are always blurred.

`check_privacy.swift` is a second opinion on the blurring, using Apple's people and face detector.

## Results on Warehouse_026 (4 cameras, 1 minute)

- **Privacy:** Apple's detector finds 252 people in the original videos (2 looks per second) and 0 in the blurred ones. A test like this can miss someone, so look through a video before publishing it.
- **Floor areas:** bare floor and goods are clearly separated (20 samples).
- **Racks:** "full" works on the clearly visible slots. **"Empty" is not proven for racks:** no slot in these videos is completely empty.
- **Changes:** none found; no goods are put away during this minute.

The limits between full and empty were set on this same site. Expect to check them again for another warehouse.

## What it does not do

- It sees *that* goods are there, not *which* goods or how many.
- No comparison with a warehouse management system yet: that needs a customer's export.

## Sources

- Videos: NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, [CC BY 4.0](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces). Changed: people and moving objects blurred, outlines added. Name this source wherever the pictures are shown.
- YOLOX (Apache 2.0), CLIP ViT-B/16 (MIT).
