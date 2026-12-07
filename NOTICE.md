# Third-party material

## Datasets (not redistributed here)

- **Waymo Open Dataset.** Camera frames, LiDAR depth, 3D boxes, keypoints, segmentation and ego poses supervise most heads. Licensed by Waymo LLC for non-commercial use under the Waymo Dataset License Agreement for Non-Commercial Use. Register and read the terms at https://waymo.com/open/terms. Frames in `media/` are renders of validation drives, shown for non-commercial research with credit to Waymo. The exact licence wording was not re-read when this repo was written (unverified); check it before reuse. Weights trained on it are gated (see `CHECKPOINTS.md`).
- **BDD100K** (Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020). Boxes, lanes, drivable area, segmentation, traffic-light colour and GPS/IMU. Terms: https://doc.bdd100k.com/license.html (not re-read here, unverified). Frames in `media/heads_bdd_val.mp4` are renders of validation clips.
- Own recording: `media/reality_v6_vn_q1_tanbinh.mp4` is a drive recorded by the repo owner in Ho Chi Minh City. Same licence as the code unless stated otherwise.

## Teacher models (early versions only; later versions use ground truth only)

GeoCalib (camera calibration), Depth Pro (metric depth), YOLO11x with BoT-SORT (detection and tracking), TwinLiteNet+ (lanes and drivable area), Depth Anything V2 (metric depth, in the plan and pseudo-labeller). Their code and weights are not included; `src/multihead/teacher_demo.py` and `pseudo_label.py` only call them. Check each project's licence before running (YOLO11 is AGPL-3.0, unverified here).

## Third-party code

- **VideoMAE V2** (https://github.com/OpenGVLab/VideoMAEv2). The trunk is its `VisionTransformer` from `modeling_finetune.py` (itself based on BEiT, timm, DINO, DeiT). **Not vendored**: its licence file was not checked on this machine. Clone it and put `modeling_finetune.py` on the path (`work/modeling_finetune.py` is where the scripts look by default).
- **gsplat** (https://github.com/nerfstudio-project/gsplat), imported by `src/multihead/splat.py` for the Gaussian-splat head. Not vendored; Apache-2.0 per its repo (unverified here).
- **detectron2 SimpleFeaturePyramid** (Apache-2.0): the head pyramid in `heads.py` is a port of the idea, rewritten here.
- **openpilot** `driving_vision.onnx` (MIT per its repo, unverified): referenced by URL in `ego_inputs.py`; not included.
