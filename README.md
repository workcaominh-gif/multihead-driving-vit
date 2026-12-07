# multihead-driving-vit

One ViT-S video trunk with many driving heads on top: metric depth, object boxes with 3D distance and velocity, segmentation, lanes and drivable area, ego motion and path, brake and danger probability, a future-latent head and a Gaussian-splat head. It was trained on Waymo Open and BDD100K ground truth through versions V2 to V7.5 in two days (24-25 November 2026). Several heads work, several regressed between versions, the future-latent head did no better than copying the present, and no accuracy comparison against a stand-alone detector was ever run. After V7.5 the author stopped this line and restarted from a fresh design, because the version-to-version metrics did not give a trustworthy picture. This repo is the code, the per-head scoreboard and the honest record.

> **Waymo non-commercial terms.** The model was trained on the Waymo Open Dataset, which is licensed for non-commercial use only. The weights are therefore gated (see [Checkpoints](#checkpoints)). **The weights and this code must not be used to operate a vehicle or as a safety function.** This is research code.

## Demo

<!-- inline-videos -->
These play right here on GitHub (smaller copies; the full-quality files are in `media/`).

**V6 heads waymo val** ([full-quality file](media/v6_heads_waymo_val.mp4))

https://github.com/user-attachments/assets/f2dd72dd-06df-44c5-bcba-f40bb52041ab

**the same V6 heads on a BDD100K validation drive** ([full-quality file](media/v6_heads_bdd_val.mp4))

https://github.com/user-attachments/assets/4a3bb6ee-2c0d-4037-8105-5b8f288cf73e

**one cut-in drive replayed through six checkpoints, V2 epoch 1 to V5, with the encoder-feature panel** ([full-quality file](media/latent_story_cut_in_v2_to_v5.mp4))

https://github.com/user-attachments/assets/dfede7fc-3030-4d35-ad70-9145dc5dec0a

**V7 epoch 18 "reality view" render of a dense-city drive (heads drawn into a top-down chase view)** ([full-quality file](media/v7_ep18_reality_view_waymo_dense_city.mp4))

https://github.com/user-attachments/assets/9503c57f-f944-4e6d-8f64-b53da71954d1

**V7.5, 20 s of the author's own drive in Ho Chi Minh City (District 1 to Tan Binh), single forward pass** ([full-quality file](media/v7_5_reality_view_own_drive_q1.mp4))

https://github.com/user-attachments/assets/1f42d5c3-9302-4f12-8506-04448683f115

**Heads waymo val** ([full-quality file](media/heads_waymo_val.mp4))

https://github.com/user-attachments/assets/92dfaea7-005d-4d5e-90fe-aaf1e2ac128d

**Heads bdd val** ([full-quality file](media/heads_bdd_val.mp4))

https://github.com/user-attachments/assets/2d0c8aab-3a68-4510-a176-1dd53d0d9380

**Latent evolution** ([full-quality file](media/latent_evolution.mp4))

https://github.com/user-attachments/assets/18ed1c25-bd42-4364-b1f4-73faaab107dd

**Reality v6 vn q1 tanbinh** ([full-quality file](media/reality_v6_vn_q1_tanbinh.mp4))

https://github.com/user-attachments/assets/1651b3e7-1e99-4283-b59a-6a3cfcc4b4e0

**Reality v7 dense city** ([full-quality file](media/reality_v7_dense_city.mp4))

https://github.com/user-attachments/assets/95bd1eb4-2745-485c-8aac-8175e2f1a086


Hero video: [media/v6_heads_waymo_val.mp4](media/v6_heads_waymo_val.mp4). All heads of V6 drawn on a 20 s Waymo validation drive: boxes with distance, lanes and drivable area, path, brake probability. Footage: Waymo Open Dataset (non-commercial, credit Waymo).

### More demos

| Video | What it shows | Footage |
|---|---|---|
| [v6_heads_bdd_val.mp4](media/v6_heads_bdd_val.mp4) | the same V6 heads on a BDD100K validation drive | BDD100K val (credit BDD100K) |
| [latent_story_cut_in_v2_to_v5.mp4](media/latent_story_cut_in_v2_to_v5.mp4) | one cut-in drive replayed through six checkpoints, V2 epoch 1 to V5, with the encoder-feature panel | Waymo val |
| [v7_ep18_reality_view_waymo_dense_city.mp4](media/v7_ep18_reality_view_waymo_dense_city.mp4) | V7 epoch 18 "reality view" render of a dense-city drive (heads drawn into a top-down chase view) | Waymo val |
| [v7_5_reality_view_own_drive_q1.mp4](media/v7_5_reality_view_own_drive_q1.mp4) | V7.5, 20 s of the author's own drive in Ho Chi Minh City (District 1 to Tan Binh), single forward pass | the author's own recording |

These five files are on the owner's cloud drive and are copied into `media/` by the release script (`media/DRIVE_MEDIA_WANTED.txt`).

Also in `media/` (V5 renders):


- [heads_waymo_val.mp4](media/heads_waymo_val.mp4): all heads (V5) on a Waymo validation drive (Waymo Open Dataset, non-commercial, credit Waymo).
- [heads_bdd_val.mp4](media/heads_bdd_val.mp4): all heads (V5) on a BDD100K validation clip (credit BDD100K).
- [latent_evolution.mp4](media/latent_evolution.mp4): the same Waymo drive replayed at successive training checkpoints, with the encoder-feature panel.
- [reality_v6_vn_q1_tanbinh.mp4](media/reality_v6_vn_q1_tanbinh.mp4): V6 on the author's own drive in Ho Chi Minh City (District 1 to Tan Binh).
- [reality_v7_dense_city.mp4](media/reality_v7_dense_city.mp4): V7 reality-view render, probably of a Waymo validation drive (same 18.3 s length as the Waymo clip; source not re-checked, unverified).

## Results

All numbers are on the frozen "locked test" split: 99 Waymo drives (3,056 windows, stride 5) plus the BDD100K validation set. Only rows measured by the same eval call are compared. Lower is better for AbsRel, ADE and error rows.[^1]

| head | metric | V5 | V6 | V7 (ep18) | V7.3 |
|---|---|---|---|---|---|
| depth (LiDAR pixels) | AbsRel | 0.1338 | 0.1327 | 0.1884 | 0.1187 |
| depth | delta < 1.25 | 0.8538 | 0.8590 | 0.7755 | 0.8787 |
| depth, 0-10 m | AbsRel | 0.1268 | 0.1356 | 0.2538 | 0.0977 |
| object distance | AbsRel | 0.1788 | 0.1622 | 0.1060 | not measured |
| detection, all classes | mAP | 0.0354 | 0.0532 | 0.2636 | not measured |
| detection, vehicle | AP | 0.1404 | 0.1952 | 0.4975 | 0.4975 |
| detection, pedestrian | AP | 0.0195 | 0.0278 | 0.3607 | not measured |
| detection, vehicle | recall @ IoU 0.5 | 0.1972 | 0.2344 | 0.5457 | not measured |
| 3D position, matched | mean error (m) | 5.682 | 5.080 | 4.465 | not measured |
| seg mIoU (Waymo) | mIoU | 0.1982 | 0.2110 | 0.3223 | not measured |
| lane F1, 1-cell tolerance (BDD) | F1 @ 0.5 | 0.7993 | 0.8127 | 0.8110 | not measured |
| path | ADE (m) | 1.181 | 1.160 | 2.149 | not measured |
| ego motion, translation | error (m/s) | 0.5550 | 0.5440 | 1.065 | not measured |
| speed (Waymo) | MAE (m/s) | 0.7902 | 0.7130 | 1.175 | not measured |
| brake | ROC-AUC @ 1 s | 0.9059 | 0.9153 | 0.9124 | not measured |
| brake | PR-AUC @ 1 s | 0.4996 | 0.5151 | 0.5435 | not measured |
| brake, calibrated | ECE @ 1 s | 0.0193 | 0.0177 | 0.0153 | not measured |

Reading the table:

- **Two different "AbsRel" numbers.** Object-distance AbsRel for V7 is 0.1060 (distance of detected boxes). Dense depth AbsRel for V7 is 0.1884. The headline depth numbers are therefore: V6 0.1327, V7 0.1884, V7.3 0.1187 on the locked test, and 0.1105 on the 30-drive dev split for the V7.3 decoder at epoch 12 (the one inside the V7.5 file).[^1][^2]
- **V7 regressed dense depth by 42% against V6** (0.1327 to 0.1884; worse in 98 of 99 drives), while detection recall went from 0.23 to 0.55. Ego path and ego motion also got about 2x worse in V7 (path ADE 1.160 to 2.149 m).[^1][^3]
- **V7.3 fixed depth** with a private decoder trained on the frozen V7 trunk (0.1187, recall and positions unchanged). V7.5 did the same for speed, deceleration, horizon, roll, path and focal with private heads on the frozen trunk.[^3][^4]
- **The tracker's "no head is more than 3% off its best" for V7.3 is true only for the few heads V7.3 re-measured.** The scoreboard lists about 70 further heads (detection classes, segmentation, ego, brake, camera) as "measured before, missing in V7.3", so most heads were not re-checked after V7.3.[^1]

Negative results:

| claim tested | result |
|---|---|
| Future-latent head beats "copy the present" | No. Dev-subset cosine to the future latent was 0.87-0.91 (best 0.9107, V7 epoch 17), but only +0.003 to +0.011 above the copy baseline, and the model beat copy in 40-54% of windows (about a coin flip).[^1] |
| Future depth, occupancy +1 s beat copy | Occupancy IoU +1 s minus copy: -0.003 to +0.011 over V7 epochs 25-29, i.e. no reliable gain.[^1] |
| Head-to-head accuracy vs YOLO26n/s, TwinLiteNet, openpilot | **Not measured.** No labelled BDD or Waymo shards were available on the machine that ran the comparison. Only a label-free agreement test on one dashcam clip exists: on vehicles the two families agree on about 60-74% of boxes, which says nothing about who is more accurate.[^5] |
| Resolution 1 (224x384) export is usable for detection | No. The model was trained at resolution 2 (448x768); at resolution 1 agreement with YOLO fell to 0.04-0.05 vehicle recall.[^5][^6] |

Core ML export (V7.5 trunk, all phone heads, 16 frames x 224x384 input):[^6]

| package | size | Mac CPU only | Mac CPU+GPU | Mac with Neural Engine | phone |
|---|---|---|---|---|---|
| resolution 2 (trained) | 79.8 MB | 3.02 s | 0.91 s | not measured (compile hung) | **not measured** |
| resolution 1 | 73.5 MB | 0.47 s | not measured | 0.23 s | not measured |

The Mac was heavily loaded during these runs (load average 40-110), so treat the timings as rough. Max parity error of the fp16 Core ML graph vs PyTorch fp32 at resolution 2 is 9.0 m on far depth and 0.34 m on path points; whether that moves task metrics was not checked.

## What worked and what failed

Worked:
- A single trunk can carry detection with metric distance, depth, segmentation, drivable area, lanes, ego motion and braking at once. Detection mAP went from 0.035 (V5) to 0.053 (V6, after a detection-loss fix) to 0.264 (V7: human boxes, generic vehicle class, stride-4 branch, 2x input resolution).[^1]
- Brake ROC-AUC at 1 s stayed near 0.91 on the Waymo test through V5, V6 and V7; calibrated ECE improved to 0.0153.[^1]
- The scoreboard itself. `head_tracker.py` was written after the V7 depth regression went unnoticed for a version; from then on every eval was ingested and any head more than 3% worse than its best was flagged.
- Private heads on a frozen trunk repaired depth, motion, focal length and brake calibration without touching detection.

Failed or unresolved:
- **Joint fine-tuning (V7.1) made depth worse again** (0.180 to 0.225 on the dev split in epoch 1) and was stopped. Cause of the V6-to-V7 depth drop: the likeliest reason found is a 20x lower effective depth weight (V6 used a learned weight sitting at its clamp maximum of about 20; V7 used a fixed 1.0 next to six other losses). This was reasoned from the loss configuration and the V7.3 probe, not proven by an ablation (unverified).[^3]
- **Latent forecasting and occupancy forecasting gave nothing over copy** (see above).
- **No accuracy comparison against existing detectors** was run.
- **Many metrics were moving at once.** Different splits (locked test, dev, quick dev subset, 202-drive validation) and eval calls were used across versions, and only some rows are comparable. This was the main reason for the restart.
- **Teacher-label versions were abandoned.** The first plan used teacher models (GeoCalib for camera calibration, Depth Pro for metric depth, YOLO11x with BoT-SORT for boxes and tracks, TwinLiteNet+ for lanes). From the world-model run 1 onward the heads were trained on ground truth only (Waymo LiDAR, boxes and poses; BDD100K labels and GPS/IMU) so that no teacher's errors were baked in.
- Phone speed of the full model was never measured; the resolution-2 graph has 10,752 tokens and may not run on the Neural Engine (unverified).

## How it works

```mermaid
flowchart LR
  A[16 frames, 10 fps<br/>224x384, up-sampled x2] --> B[VideoMAE V2 ViT-S trunk<br/>tubelet 2, patch 16]
  B --> C[ViTDet-style pyramid]
  C --> D1[objects: heat map, box, 3D distance, velocity, dims, sub-type]
  C --> D2[depth, seg, drivable, lanes, lane type]
  B --> E1[ego: path, motion, speed, brake, decel]
  B --> E2[camera: horizon, roll, focal]
  B --> E3[latent forecast, keypoints, occupancy]
  B --> E4[Gaussian-splat head via gsplat]
  B --> F[V7.3 / V7.5 private heads on the frozen trunk]
```

- Trunk: VideoMAE V2 ViT-S (tubelet 2, patch 16), initialised from a collision-warning checkpoint ("gen0"), trained unfrozen with a learned (Kendall) loss weight per head in V2-V6 and fixed loss weights in V7 (`v7_loss_weights.json`), bf16 autocast, EMA.
- Version history (all in `src/multihead/`, descriptions from the commit log):

| version | change |
|---|---|
| teacher stage | pseudo-labels from GeoCalib, Depth Pro, YOLO11x+BoT-SORT, TwinLiteNet+ (`pseudo_label.py`, `teacher_demo.py`, `validate_teachers.py`) |
| run 1 / V2 | ground truth only, 7 core heads with brake first (`world.py`, `world_train.py`); V2 adds segmentation, drivable, lanes, lights, BDD data, LiDAR depth |
| V3 | continuation with BDD and LiDAR depth; brake over-prediction fix |
| V5 | feed-forward Gaussian-splat head with masked multi-frame render loss |
| V6 | detection fix (ignore masks, 96 objects per window, size/distance/AP eval) |
| V7 | every-frame windows, human boxes, generic vehicle plus sub-types, cones, side cameras, Waymo segmentation, IMU brake labels, stride-4 branch, 2x input, fixed loss weights |
| V7.1 | joint perception fine-tune; stopped, depth regressed |
| V7.2 | frozen trunk: motion, focal, Platt brake calibration |
| V7.3 | private depth decoder on the frozen trunk |
| V7.4 | frozen-trunk readout probes |
| V7.5 | private speed, decel, horizon, roll, path heads; one-file bundle (`v75_bundle.py`) |

## How to run

The training data and weights are not included, so end-to-end runs need your own copy of Waymo Open (registered) and BDD100K and, for the weights, the gated release. What runs on a plain machine (Python 3, standard library only; checked on 7 December 2026 in a clean shell):

```bash
# per-head scoreboard tool and the committed scoreboard
sh scripts/show_scoreboard.sh        # prints the tool's usage, then the first 60 lines of docs/head_scoreboard.md
python3 src/multihead/head_tracker.py --add RESULT.json --tag v7.3_ep04 --split locked_test --report   # RESULT.json = your own eval output
```

With a GPU and the data (layout and flags in the file headers). On 7 December every script below was byte-compiled and its `--help` printed with torch 2.15.0 on a Mac; none of them was run on data after the extraction, so a full training or evaluation run is (unverified):

```bash
pip install -r requirements.txt
git clone https://github.com/OpenGVLab/VideoMAEv2 && cp VideoMAEv2/models/modeling_finetune.py work/   # VideoMAE V2 network definition (gt_job_v7.sh also fetches it with wget)
cd src/multihead
python gt_pack_waymo.py --help      # pack Waymo camera+LiDAR ground truth into shards
python gt_pack_bdd.py --help        # pack BDD100K shards
sh gt_job_v7.sh                     # V7 training driver, GPU box; paths are under work/ and data/ (see its header for the environment variables)
python gt_eval7.py --help           # locked-test eval, feeds head_tracker.py
python convert_hydra_full.py --help # Core ML export (resolution 2); needs coremltools
```

To use the released weights, request the gated file (see Checkpoints), pass it as `--ckpt` to `gt_eval7.py` (`gt_eval.load_ema` detects the `v75` key in the bundle and attaches the private heads, see the docstring of `src/multihead/v75_bundle.py`; the bundle contents are in `docs/v7_5_manifest.json`). Not run here (unverified).

## Checkpoints

Weights are not in git. The final model `v7_5.pt` (86.6 MB, sha256 in [CHECKPOINTS.md](CHECKPOINTS.md)) is trained on Waymo Open and is therefore **gated**: it goes to a gated Hugging Face repository (access after confirming Waymo Open Dataset registration), not to the public GitHub Release. The GitHub Release [v1.0](https://github.com/workcaominh-gif/multihead-driving-vit/releases/tag/v1.0) carries only the checksums and a pointer to the gated repository. The per-epoch trunk checkpoint (V7 epoch 18) is listed in `release/DRIVE_CHECKPOINTS_WANTED.txt` as gated too. The weights may not be used to operate a vehicle.

## Data and licences

- Waymo Open Dataset (non-commercial licence, credit Waymo LLC): camera, LiDAR, boxes, keypoints, segmentation, poses.
- BDD100K (credit Yu et al., CVPR 2020): boxes, lanes, drivable area, segmentation, traffic lights, GPS/IMU.
- Teacher models in the first version only: GeoCalib, Depth Pro, YOLO11x + BoT-SORT, TwinLiteNet+, Depth Anything V2.
- Own drive: Ho Chi Minh City recording used in one demo.
- Details and third-party code in [NOTICE.md](NOTICE.md). Code here is MIT ([LICENSE](LICENSE)); data and weights are not.

## Limitations

- Trained and evaluated on Waymo (US) and BDD100K (US) scenes; the Ho Chi Minh City demo is qualitative only, with no labels or metric.
- Cyclist rows rest on 13-375 objects and are noisy; cone/barrier recall is at most 0.017.
- Dense depth, path and ego motion each regressed at least once between versions; trust only the rows in the table above for the version named.
- No head-to-head vs deployed detectors, no phone timing, no safety validation. Not for driving.
- Imports and entry points were not re-run after extraction (see How to run).

## Citation

- Wang et al., "VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking", CVPR 2023 (trunk).
- Sun et al., "Scalability in Perception for Autonomous Driving: Waymo Open Dataset", CVPR 2020.
- Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020.
- Li et al., "Exploring Plain Vision Transformer Backbones for Object Detection" (ViTDet pyramid), ECCV 2022.
- Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", SIGGRAPH 2023; gsplat library (Ye et al.).

[^1]: Private research repo `docs/head_scoreboard.md` (copy in `docs/head_scoreboard.md`), per-head table for split `locked_test|waymo3056w|bdd2400s2059v`; latent and occupancy rows from the `dev_subset` / `trainquick` table of the same file.
[^2]: `docs/v71_review_2026-11-25.md` (v7.3 depth section; locked-test 0.1187, dev 0.1105 at epoch 12) and `docs/hydra_full_export.md` (dev AbsRel 0.1105 in the `depth` row); manifest in `docs/v7_5_manifest.json`.
[^3]: `docs/v71_review_2026-11-25.md` (V7.1 stop, v7.3 depth probe, loss-weight analysis, 98 of 99 drives).
[^4]: `edge/v75/v7_5_manifest.json` (copy in `docs/v7_5_manifest.json`).
[^5]: `docs/hydra_h2h.md` (copy in `docs/hydra_h2h.md`).
[^6]: `docs/hydra_full_export.md` (copy in `docs/hydra_full_export.md`).
