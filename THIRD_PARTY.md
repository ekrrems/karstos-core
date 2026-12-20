# Third-party software, models and data

None of the code or models below is stored in this repository; the scripts download them. If you ship a product that contains them, their license texts must come with it.

| What | Used for | License |
|---|---|---|
| OpenCV | images, geometry | Apache 2.0 |
| Ceres Solver | optimization | BSD 3-Clause; optional parts such as SuiteSparse have their own, partly GPL, so check how it was built before shipping |
| Eigen | matrices | MPL 2.0 |
| cpp-httplib | live page | MIT |
| NumPy | CCTV tool | BSD 3-Clause |
| ONNX Runtime | runs the models | MIT |
| tokenizers | CLIP text input | Apache 2.0 |
| FFmpeg | video, called as a separate program | LGPL or GPL, depending on the build |
| YOLOX-m | finds people | Apache 2.0 |
| SAM 2.1 tiny | shapes | Apache 2.0 |
| CLIP ViT-B/16 | full or empty | MIT |
| Depth Anything V2 **Small** | distance | Apache 2.0 (the larger versions are non-commercial) |

## Pictures in this repository

`docs/cctv_demo.gif` is made from NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: people and moving objects blurred, outlines, labels and a floor plan added. Our LICENSE does not cover this material.
