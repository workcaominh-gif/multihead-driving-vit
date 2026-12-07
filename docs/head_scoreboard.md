# Per-head scoreboard

Generated 2026-11-25 18:53 by `src/multihead/head_tracker.py`. Tolerance: a head is OFF TRACK when the latest version is more than 3% worse than the best version in the same comparable group.

## How to hook it in

Every training or eval job must call the tracker after each eval, so a regression shows up the same hour, not three versions later:

```
python eval/fcw/hydra/head_tracker.py --add RESULT.json --tag v7.3_ep04 --split locked_test --report
```

* `--add` takes any eval JSON (`gt_eval7.py` output, `step0.json`, `val_epNN.json`, `v72_train.py` `results_*.json`, `*_final.json`) or a run's `metrics.jsonl` (one record per epoch). Files that hold several runs (step0) are split into one record per run and `--tag` is ignored for them.
* `--split` is `locked_test` for the frozen 99-drive test split, `dev` for the 30-drive dev split, `dev_subset` for the quick in-training eval, `val202` for the old v5/v6 final eval on all 202 drives. Records are compared only inside the same split AND the same eval call (windows, stride, drives). Never add a model under `locked_test` unless it came from the same `gt_eval7.py` call as the step0 baselines (stride 5, 3056 windows).
* Tags sort by version: `v5`, `v6`, `v7_ep18`, `v7.1_ep05`, `v7.2`, `v7.3_ep04`. Re-adding the same tag/split/call replaces the record.
* Wire it in: `gt_job_v7.sh` / `v72_train.py` end with `python head_tracker.py --add "$OUT" --tag "$TAG" --split locked_test --report` and print the OFF TRACK section; ship nothing while that section lists a head.
* Raw JSON copies live in `results/scoreboard/raw/` (not included; the raw eval JSON files are not in this repo); the machine-readable state is `results/scoreboard/head_scoreboard.json`. Regenerate this file with `--report`.

## OFF TRACK

Reference group: split `locked_test`, eval call `locked_test|waymo3056w|bdd2400s2059v`, versions v5, v6, v7_ep18, v7.3. Latest version: **v7.3**.

### Heads worse than 3% vs best version (latest vs best)

| head | latest | best | gap |
|---|---|---|---|
| none | | | |

### Heads measured before but missing in latest version (v7.3)

- recall vehicle @IoU0.5: best 0.5457 (v7_ep18)
- precision vehicle @IoU0.5: best 0.5633 (v7_ep18)
- recall pedestrian @IoU0.5: best 0.3932 (v7_ep18)
- precision pedestrian @IoU0.5: best 0.5900 (v7_ep18)
- AP pedestrian: best 0.3607 (v7_ep18)
- recall cyclist @IoU0.5: best 0.0347 (v7_ep18)
- precision cyclist @IoU0.5: best 0.8667 (v7_ep18)
- AP cyclist: best 0.1187 (v7_ep18)
- recall sign @IoU0.5: best 0.3436 (v7_ep18)
- precision sign @IoU0.5: best 0.4160 (v7_ep18)
- AP sign: best 0.3214 (v7_ep18)
- recall all classes: best 0.4946 (v7_ep18)
- precision all classes: best 0.5369 (v7_ep18)
- mAP: best 0.2636 (v7_ep18)
- recall traffic light (BDD): best 0.4695 (v7_ep18)
- recall cone/barrier: best 0.0167 (v7_ep18)
- recall small h<16px: best 0.4189 (v7_ep18)
- recall mid h16-48px: best 0.5952 (v7_ep18)
- recall large h>48px: best 0.6983 (v7_ep18)
- pedestrian recall h<16px: best 0.2564 (v7_ep18)
- pedestrian recall h16-48px: best 0.4958 (v7_ep18)
- sub-type accuracy (car/truck/moto/bike): best 0.9830 (v7_ep18)
- distance AbsRel (objects): best 0.1060 (v7_ep18)
- distance AbsRel 0-10 m: best 0.1595 (v7_ep18)
- distance AbsRel 10-20 m: best 0.0999 (v7_ep18)
- distance AbsRel 20-40 m: best 0.1030 (v7_ep18)
- distance AbsRel 40+ m: best 0.1049 (v7_ep18)
- dims MAE vehicle (m, mean l/w/h): best 0.2893 (v7_ep18)
- dims MAE pedestrian (m, mean l/w/h): best 0.1093 (v5)
- dims MAE cyclist (m, mean l/w/h): best 0.1860 (v7_ep18)
- dims MAE sign (m, mean l/w/h): best 0.1353 (v7_ep18)
- matched position error mean (m): best 4.465 (v7_ep18)
- matched position error median (m): best 3.109 (v7_ep18)
- relative velocity error (m/s): best 1.047 (v5)
- future position error +0.5s (m): best 0.5620 (v6)
- future position error +1.0s (m): best 1.134 (v6)
- future position error +1.5s (m): best 1.733 (v6)
- seg mIoU (Waymo): best 0.3223 (v7_ep18)
- seg mIoU (BDD): best 0.2845 (v6)
- drivable mIoU 3-class (BDD): best 0.7537 (v6)
- drivable IoU binary (Waymo): best 0.9070 (v7_ep18)
- lane F1 @0.5 exact (BDD): best 0.6158 (v7_ep18)
- lane F1 @0.5 1-cell tolerance (BDD): best 0.8127 (v6)
- lane F1 @0.5 1-cell tolerance (Waymo): best 0.5347 (v7_ep18)
- traffic light colour accuracy (BDD): best 0.8218 (v7_ep18)
- path ADE (m): best 1.160 (v6)
- path FDE @3 s (m): best 2.424 (v6)
- ego motion translation error (m/s): best 0.5440 (v6)
- ego motion yaw-rate error (deg/s): best 0.3350 (v6)
- ego dz bias, abs (m): best 0.0001 (v5)
- ego pitch bias, abs (deg): best 0.0039 (v6)
- 120 s dead-reckon height drift, Waymo (m): best 17.680 (v6)
- 120 s dead-reckon tilt, Waymo (deg): best 2.610 (v6)
- 120 s dead-reckon height drift, BDD video (m): best 36.080 (v7_ep18)
- 120 s dead-reckon tilt, BDD video (deg): best 6.790 (v7_ep18)
- speed MAE Waymo (m/s): best 0.7130 (v6)
- speed MAE BDD video (m/s): best 1.724 (v7_ep18)
- speed MAE BDD static (m/s): best 3.034 (v6)
- horizon error (px @ native 224-px height): best 2.668 (v5)
- roll error (deg): best 0.5520 (v6)
- focal log-error, synthetic seen zoom (%): best 26.317 (v7_ep18)
- focal log-error, synthetic unseen zoom (%): best 66.875 (v7_ep18)
- brake ROC-AUC @0.5s: best 0.9327 (v6)
- brake ROC-AUC @1s: best 0.9153 (v6)
- brake ROC-AUC @2s: best 0.9121 (v6)
- brake PR-AUC (AP) @1s: best 0.5435 (v7_ep18)
- brake ECE @1s (raw): best 0.0304 (v5)
- brake Brier @1s (raw): best 0.0403 (v5)
- abs(mean P / prevalence - 1) @1s (raw): best 0.4115 (v5)
- brake ECE @1s (calibrated): best 0.0153 (v7_ep18)
- brake Brier @1s (calibrated): best 0.0383 (v7_ep18)
- abs(mean P / prevalence - 1) @1s (calibrated): best 0.2656 (v7_ep18)
- brake ROC-AUC @1s BDD video (IMU labels): best 0.9052 (v7_ep18)
- decel MAE (m/s2): best 0.2791 (v6)

### Regressions earlier in the history (a version worse than the best before it by more than 3%)

| head | version | value | best before | gap |
|---|---|---|---|---|
| depth AbsRel 0-10 m | v7_ep18 | 0.2538 | 0.1268 (v5) | +100.2% worse |
| depth AbsRel (LiDAR px) | v7_ep18 | 0.1884 | 0.1327 (v6) | +42.0% worse |
| depth AbsRel 10-20 m | v7_ep18 | 0.1584 | 0.1176 (v6) | +34.7% worse |
| brake ECE @1s (raw) | v6 | 0.0386 | 0.0304 (v5) | +27.0% worse |
| abs(mean P / prevalence - 1) @1s (raw) | v6 | 0.5139 | 0.4115 (v5) | +24.9% worse |
| depth AbsRel 20-40 m | v7_ep18 | 0.1706 | 0.1426 (v6) | +19.6% worse |
| dims MAE sign (m, mean l/w/h) | v6 | 0.1770 | 0.1493 (v5) | +18.5% worse |
| depth AbsRel 40+ m | v7_ep18 | 0.1873 | 0.1629 (v6) | +15.0% worse |
| depth delta<1.25 | v7_ep18 | 0.7755 | 0.8590 (v6) | +9.7% worse |
| depth AbsRel 0-10 m | v6 | 0.1356 | 0.1268 (v5) | +6.9% worse |
| brake Brier @1s (raw) | v6 | 0.0425 | 0.0403 (v5) | +5.4% worse |
| dims MAE pedestrian (m, mean l/w/h) | v6 | 0.1137 | 0.1093 (v5) | +4.0% worse |

### Untracked heads (no metric in any record)

- focal error on a real second lens (`focal_real_lens`): BDD has no calibration and Waymo cameras share one lens model (v72 'focal_second_camera'); no labelled real second lens exists.

### Heads with no locked-test metric (only on dev / dev-subset / other calls)

- recall objects within 10 m (`det_recall_nlt_within_10m`)
- recall box height > 40% of frame (`det_recall_nlt_box_height_gt_40pct_frame`)
- recall truncated (touching border) (`det_recall_nlt_truncated_touching_border`)
- recall vehicle within 10 m (`det_recall_nlt_vehicle_within_10m`)
- recall vehicle box height > 40% of frame (`det_recall_nlt_vehicle_box_height_gt_40pct`)
- recall vehicle truncated (`det_recall_nlt_vehicle_truncated`)
- composed motion chain end error (% of path) (`ego_chain_err_pct`)
- keypoints PCK@0.1 (`kp_pck10`)
- keypoints PCK@0.2 (`kp_pck20`)
- future latent cosine (raw) (`latent_cos_raw`)
- future latent cosine minus copy baseline (`latent_vs_copy`)
- share of windows beating copy (latent) (`latent_beats_copy`)
- future depth AbsRel: copy minus model (`fdepth_vs_copy`)
- occupancy IoU +1s minus copy baseline (`occ_vs_copy_1s`)
- occupancy IoU now (`occ_iou_now`)
- splat PSNR same view (dB) (`splat_psnr_same`)
- splat PSNR temporal (dB) (`splat_psnr_temporal`)
- splat PSNR dynamic (dB) (`splat_psnr_dyn`)
- splat PSNR cross-camera (dB) (`splat_psnr_xcam`)
- splat PSNR behind (dB) (`splat_psnr_behind`)
- splat depth AbsRel (`splat_depth_absrel`)

Known structural gaps from the audit: scene/weather accuracy, accel head, `lane_type`, side-camera depth, traffic-light recall on Waymo (no labels), truck_bus / motorbike recall (only the sub-type accuracy exists), focal on a real second lens.

## Per-head table, locked test split (`locked_test|waymo3056w|bdd2400s2059v`)

Columns = versions on the same split and eval call; best value in **bold**; (!) = latest version OFF TRACK. BDD heads come from the same call (BDD val). Cyclist rows rest on 13-375 objects: noisy.

| head | better | v5 | v6 | v7_ep18 | v7.3 | best |
|---|---|---|---|---|---|---|
| **detection** | | | | | | |
| recall vehicle @IoU0.5 | up | 0.1972 | 0.2344 | **0.5457** | - | 0.5457 (v7_ep18) |
| precision vehicle @IoU0.5 | up | 0.4845 | 0.5623 | **0.5633** | - | 0.5633 (v7_ep18) |
| AP vehicle | up | 0.1404 | 0.1952 | **0.4975** | **0.4975** | 0.4975 (v7_ep18) |
| recall pedestrian @IoU0.5 | up | 0.0624 | 0.0706 | **0.3932** | - | 0.3932 (v7_ep18) |
| precision pedestrian @IoU0.5 | up | 0.1573 | 0.1599 | **0.5900** | - | 0.59 (v7_ep18) |
| AP pedestrian | up | 0.0195 | 0.0278 | **0.3607** | - | 0.3607 (v7_ep18) |
| recall cyclist @IoU0.5 | up | 0.0000 | 0.0053 | **0.0347** | - | 0.0347 (v7_ep18) |
| precision cyclist @IoU0.5 | up | 0.0000 | 0.2500 | **0.8667** | - | 0.8667 (v7_ep18) |
| AP cyclist | up | 0.0009 | 0.0042 | **0.1187** | - | 0.1187 (v7_ep18) |
| recall sign @IoU0.5 | up | 0.0502 | 0.0928 | **0.3436** | - | 0.3436 (v7_ep18) |
| precision sign @IoU0.5 | up | 0.0984 | 0.1375 | **0.4160** | - | 0.416 (v7_ep18) |
| AP sign | up | 0.0162 | 0.0390 | **0.3214** | - | 0.3214 (v7_ep18) |
| recall all classes | up | 0.1588 | 0.1902 | **0.4946** | - | 0.4946 (v7_ep18) |
| precision all classes | up | 0.3909 | 0.4260 | **0.5369** | - | 0.5369 (v7_ep18) |
| mAP | up | 0.0354 | 0.0532 | **0.2636** | - | 0.2636 (v7_ep18) |
| recall traffic light (BDD) | up | 0.0106 | 0.0852 | **0.4695** | - | 0.4695 (v7_ep18) |
| recall cone/barrier | up | 0.0000 | 0.0000 | **0.0167** | - | 0.0167 (v7_ep18) |
| **small objects** | | | | | | |
| recall small h<16px | up | 0.0452 | 0.0651 | **0.4189** | - | 0.4189 (v7_ep18) |
| recall mid h16-48px | up | 0.2994 | 0.3443 | **0.5952** | - | 0.5952 (v7_ep18) |
| recall large h>48px | up | 0.5149 | 0.5870 | **0.6983** | - | 0.6983 (v7_ep18) |
| pedestrian recall h<16px | up | 0.0011 | 0.0031 | **0.2564** | - | 0.2564 (v7_ep18) |
| pedestrian recall h16-48px | up | 0.0804 | 0.0978 | **0.4958** | - | 0.4958 (v7_ep18) |
| **detection** | | | | | | |
| sub-type accuracy (car/truck/moto/bike) | up | 0.0067 | 0.1725 | **0.9830** | - | 0.983 (v7_ep18) |
| **distance** | | | | | | |
| distance AbsRel (objects) | down | 0.1788 | 0.1622 | **0.1060** | - | 0.106 (v7_ep18) |
| distance AbsRel 0-10 m | down | 0.1960 | 0.1695 | **0.1595** | - | 0.1595 (v7_ep18) |
| distance AbsRel 10-20 m | down | 0.1932 | 0.1659 | **0.0999** | - | 0.0999 (v7_ep18) |
| distance AbsRel 20-40 m | down | 0.2031 | 0.1880 | **0.1030** | - | 0.103 (v7_ep18) |
| distance AbsRel 40+ m | down | 0.1191 | 0.1202 | **0.1049** | - | 0.1049 (v7_ep18) |
| **depth** | | | | | | |
| depth AbsRel (LiDAR px) | down | 0.1338 | 0.1327 | 0.1884 | **0.1187** | 0.1187 (v7.3) |
| depth delta<1.25 | up | 0.8538 | 0.8590 | 0.7755 | **0.8787** | 0.8787 (v7.3) |
| depth AbsRel 0-10 m | down | 0.1268 | 0.1356 | 0.2538 | **0.0977** | 0.0977 (v7.3) |
| depth AbsRel 10-20 m | down | 0.1222 | 0.1176 | 0.1584 | **0.1123** | 0.1123 (v7.3) |
| depth AbsRel 20-40 m | down | 0.1463 | 0.1426 | 0.1706 | **0.1338** | 0.1338 (v7.3) |
| depth AbsRel 40+ m | down | 0.1688 | 0.1629 | 0.1873 | **0.1616** | 0.1616 (v7.3) |
| **object dims** | | | | | | |
| dims MAE vehicle (m, mean l/w/h) | down | 0.3520 | 0.3613 | **0.2893** | - | 0.2893 (v7_ep18) |
| dims MAE pedestrian (m, mean l/w/h) | down | **0.1093** | 0.1137 | 0.1317 | - | 0.1093 (v5) |
| dims MAE cyclist (m, mean l/w/h) | down | - | 0.2950 | **0.1860** | - | 0.186 (v7_ep18) |
| dims MAE sign (m, mean l/w/h) | down | 0.1493 | 0.1770 | **0.1353** | - | 0.1353 (v7_ep18) |
| **3D position** | | | | | | |
| matched position error mean (m) | down | 5.682 | 5.080 | **4.465** | - | 4.465 (v7_ep18) |
| matched position error median (m) | down | 4.484 | 3.885 | **3.109** | - | 3.109 (v7_ep18) |
| relative velocity error (m/s) | down | **1.047** | 1.051 | 1.555 | - | 1.047 (v5) |
| future position error +0.5s (m) | down | 0.5660 | **0.5620** | 0.6250 | - | 0.562 (v6) |
| future position error +1.0s (m) | down | 1.146 | **1.134** | 1.250 | - | 1.134 (v6) |
| future position error +1.5s (m) | down | 1.763 | **1.733** | 1.874 | - | 1.733 (v6) |
| **scene** | | | | | | |
| seg mIoU (Waymo) | up | 0.1982 | 0.2110 | **0.3223** | - | 0.3223 (v7_ep18) |
| seg mIoU (BDD) | up | 0.2613 | **0.2845** | 0.2725 | - | 0.2845 (v6) |
| drivable mIoU 3-class (BDD) | up | 0.7327 | **0.7537** | 0.7166 | - | 0.7537 (v6) |
| drivable IoU binary (Waymo) | up | 0.2858 | 0.2836 | **0.9070** | - | 0.907 (v7_ep18) |
| lane F1 @0.5 exact (BDD) | up | 0.5916 | 0.6086 | **0.6158** | - | 0.6158 (v7_ep18) |
| lane F1 @0.5 1-cell tolerance (BDD) | up | 0.7993 | **0.8127** | 0.8110 | - | 0.8127 (v6) |
| lane F1 @0.5 1-cell tolerance (Waymo) | up | 0.3029 | 0.2984 | **0.5347** | - | 0.5347 (v7_ep18) |
| traffic light colour accuracy (BDD) | up | 0.6969 | 0.7333 | **0.8218** | - | 0.8218 (v7_ep18) |
| **path / ego** | | | | | | |
| path ADE (m) | down | 1.181 | **1.160** | 2.149 | - | 1.16 (v6) |
| path FDE @3 s (m) | down | 2.466 | **2.424** | 4.110 | - | 2.424 (v6) |
| ego motion translation error (m/s) | down | 0.5550 | **0.5440** | 1.065 | - | 0.544 (v6) |
| ego motion yaw-rate error (deg/s) | down | 0.3640 | **0.3350** | 0.7720 | - | 0.335 (v6) |
| ego dz bias, abs (m) | down | **0.0001** | 0.0005 | 0.0013 | - | 0.0001 (v5) |
| ego pitch bias, abs (deg) | down | 0.0064 | **0.0039** | 0.1239 | - | 0.0039 (v6) |
| 120 s dead-reckon height drift, Waymo (m) | down | 22.840 | **17.680** | 44.560 | - | 17.68 (v6) |
| 120 s dead-reckon tilt, Waymo (deg) | down | 2.780 | **2.610** | 8.330 | - | 2.61 (v6) |
| 120 s dead-reckon height drift, BDD video (m) | down | 92.580 | 67.650 | **36.080** | - | 36.08 (v7_ep18) |
| 120 s dead-reckon tilt, BDD video (deg) | down | 12.360 | 9.790 | **6.790** | - | 6.79 (v7_ep18) |
| speed MAE Waymo (m/s) | down | 0.7902 | **0.7130** | 1.175 | - | 0.713 (v6) |
| speed MAE BDD video (m/s) | down | 1.868 | 1.785 | **1.724** | - | 1.724 (v7_ep18) |
| speed MAE BDD static (m/s) | down | 3.213 | **3.034** | 3.734 | - | 3.034 (v6) |
| **camera** | | | | | | |
| horizon error (px @ native 224-px height) | down | **2.668** | 2.681 | 4.399 | - | 2.668 (v5) |
| roll error (deg) | down | 0.5680 | **0.5520** | 0.7350 | - | 0.552 (v6) |
| focal log-error, synthetic seen zoom (%) | down | - | - | **26.317** | - | 26.32 (v7_ep18) |
| focal log-error, synthetic unseen zoom (%) | down | - | - | **66.875** | - | 66.88 (v7_ep18) |
| **brake** | | | | | | |
| brake ROC-AUC @0.5s | up | 0.9223 | **0.9327** | 0.9239 | - | 0.9327 (v6) |
| brake ROC-AUC @1s | up | 0.9059 | **0.9153** | 0.9124 | - | 0.9153 (v6) |
| brake ROC-AUC @2s | up | 0.9031 | **0.9121** | 0.9063 | - | 0.9121 (v6) |
| brake PR-AUC (AP) @1s | up | 0.4996 | 0.5151 | **0.5435** | - | 0.5435 (v7_ep18) |
| brake ECE @1s (raw) | down | **0.0304** | 0.0386 | 0.0481 | - | 0.0304 (v5) |
| brake Brier @1s (raw) | down | **0.0403** | 0.0425 | 0.0477 | - | 0.04031 (v5) |
| abs(mean P / prevalence - 1) @1s (raw) | down | **0.4115** | 0.5139 | 0.8351 | - | 0.4115 (v5) |
| brake ECE @1s (calibrated) | down | 0.0193 | 0.0177 | **0.0153** | - | 0.0153 (v7_ep18) |
| brake Brier @1s (calibrated) | down | 0.0415 | 0.0409 | **0.0383** | - | 0.03829 (v7_ep18) |
| abs(mean P / prevalence - 1) @1s (calibrated) | down | 0.3281 | 0.3073 | **0.2656** | - | 0.2656 (v7_ep18) |
| brake ROC-AUC @1s BDD video (IMU labels) | up | 0.8596 | 0.8444 | **0.9052** | - | 0.9052 (v7_ep18) |
| decel MAE (m/s2) | down | 0.2863 | **0.2791** | 0.3204 | - | 0.2791 (v6) |

## Other splits and eval calls (NOT comparable with the locked test table)

### split `dev`, eval call `dev|waymo477w|bdd600s679v`  - not comparable with the locked test table

| head | better | v7_ep18 | v7.1_ep01 | best |
|---|---|---|---|---|
| **detection** | | | | |
| recall vehicle @IoU0.5 | up | **0.5079** | 0.5031 | 0.5079 (v7_ep18) |
| precision vehicle @IoU0.5 | up | 0.5451 | **0.5499** | 0.5499 (v7.1_ep01) |
| AP vehicle | up | 0.4478 | **0.4586** | 0.4586 (v7.1_ep01) |
| recall pedestrian @IoU0.5 (!) | up | **0.3739** | 0.3523 | 0.3739 (v7_ep18) |
| precision pedestrian @IoU0.5 | up | 0.5180 | **0.5397** | 0.5397 (v7.1_ep01) |
| AP pedestrian | up | **0.3358** | 0.3338 | 0.3358 (v7_ep18) |
| recall cyclist @IoU0.5 | up | **0.0000** | **0.0000** | 0 (v7_ep18) |
| precision cyclist @IoU0.5 | up | - | **0.0000** | 0 (v7.1_ep01) |
| AP cyclist (!) | up | **0.1112** | 0.0342 | 0.1112 (v7_ep18) |
| recall sign @IoU0.5 | up | 0.2044 | **0.2390** | 0.239 (v7.1_ep01) |
| precision sign @IoU0.5 (!) | up | **0.3163** | 0.2749 | 0.3163 (v7_ep18) |
| AP sign | up | 0.1729 | **0.1772** | 0.1772 (v7.1_ep01) |
| recall all classes | up | **0.4475** | 0.4437 | 0.4475 (v7_ep18) |
| precision all classes | up | **0.5149** | 0.5076 | 0.5149 (v7_ep18) |
| mAP (!) | up | **0.2244** | 0.2109 | 0.2244 (v7_ep18) |
| recall cone/barrier | up | 0.0325 | **0.0649** | 0.0649 (v7.1_ep01) |
| **small objects** | | | | |
| recall small h<16px | up | 0.3472 | **0.3514** | 0.3514 (v7.1_ep01) |
| recall mid h16-48px | up | **0.5955** | 0.5887 | 0.5955 (v7_ep18) |
| recall large h>48px (!) | up | **0.6660** | 0.5950 | 0.666 (v7_ep18) |
| pedestrian recall h<16px (!) | up | **0.2473** | 0.2354 | 0.2473 (v7_ep18) |
| pedestrian recall h16-48px (!) | up | **0.5125** | 0.4775 | 0.5125 (v7_ep18) |
| **detection** | | | | |
| sub-type accuracy (car/truck/moto/bike) | up | 0.9620 | **0.9676** | 0.9676 (v7.1_ep01) |
| **distance** | | | | |
| distance AbsRel (objects) (!) | down | **0.1102** | 0.1440 | 0.1102 (v7_ep18) |
| distance AbsRel 0-10 m (!) | down | **0.2738** | 0.3588 | 0.2738 (v7_ep18) |
| distance AbsRel 10-20 m (!) | down | **0.1073** | 0.1905 | 0.1073 (v7_ep18) |
| distance AbsRel 20-40 m (!) | down | **0.1076** | 0.1602 | 0.1076 (v7_ep18) |
| distance AbsRel 40+ m | down | 0.0952 | **0.0940** | 0.094 (v7.1_ep01) |
| **depth** | | | | |
| depth AbsRel (LiDAR px) (!) | down | **0.1797** | 0.2253 | 0.1797 (v7_ep18) |
| depth delta<1.25 (!) | up | **0.7805** | 0.7320 | 0.7805 (v7_ep18) |
| depth AbsRel 0-10 m (!) | down | **0.2459** | 0.3457 | 0.2459 (v7_ep18) |
| depth AbsRel 10-20 m (!) | down | **0.1462** | 0.1904 | 0.1462 (v7_ep18) |
| depth AbsRel 20-40 m (!) | down | **0.1630** | 0.1777 | 0.163 (v7_ep18) |
| depth AbsRel 40+ m | down | 0.1848 | **0.1696** | 0.1696 (v7.1_ep01) |
| **object dims** | | | | |
| dims MAE vehicle (m, mean l/w/h) | down | 0.2937 | **0.2780** | 0.278 (v7.1_ep01) |
| dims MAE pedestrian (m, mean l/w/h) | down | 0.1310 | **0.1297** | 0.1297 (v7.1_ep01) |
| dims MAE sign (m, mean l/w/h) (!) | down | **0.1887** | 0.1973 | 0.1887 (v7_ep18) |
| **3D position** | | | | |
| matched position error mean (m) (!) | down | **4.337** | 5.022 | 4.337 (v7_ep18) |
| matched position error median (m) (!) | down | **3.112** | 3.992 | 3.112 (v7_ep18) |
| relative velocity error (m/s) | down | 1.471 | **1.435** | 1.435 (v7.1_ep01) |
| future position error +0.5s (m) | down | 0.5310 | **0.5090** | 0.509 (v7.1_ep01) |
| future position error +1.0s (m) | down | 1.043 | **0.9980** | 0.998 (v7.1_ep01) |
| future position error +1.5s (m) | down | 1.540 | **1.478** | 1.478 (v7.1_ep01) |
| **scene** | | | | |
| seg mIoU (Waymo) | up | **0.3415** | 0.3343 | 0.3415 (v7_ep18) |
| seg mIoU (BDD) | up | 0.2725 | **0.2837** | 0.2837 (v7.1_ep01) |
| drivable IoU binary (Waymo) | up | 0.9288 | **0.9301** | 0.9301 (v7.1_ep01) |
| lane F1 @0.5 1-cell tolerance (Waymo) | up | 0.5599 | **0.5603** | 0.5603 (v7.1_ep01) |
| **path / ego** | | | | |
| path ADE (m) | down | **1.989** | 2.004 | 1.989 (v7_ep18) |
| path FDE @3 s (m) (!) | down | **3.709** | 3.828 | 3.709 (v7_ep18) |
| ego motion translation error (m/s) (!) | down | **0.9860** | 1.122 | 0.986 (v7_ep18) |
| ego motion yaw-rate error (deg/s) | down | **0.8370** | 0.8620 | 0.837 (v7_ep18) |
| ego dz bias, abs (m) | down | **0.0022** | 0.0033 | 0.0022 (v7_ep18) |
| ego pitch bias, abs (deg) | down | 0.0804 | **0.0280** | 0.028 (v7.1_ep01) |
| 120 s dead-reckon height drift, Waymo (m) (!) | down | **19.920** | 21.480 | 19.92 (v7_ep18) |
| 120 s dead-reckon tilt, Waymo (deg) | down | 7.310 | **5.260** | 5.26 (v7.1_ep01) |
| 120 s dead-reckon height drift, BDD video (m) | down | 39.500 | **17.640** | 17.64 (v7.1_ep01) |
| 120 s dead-reckon tilt, BDD video (deg) | down | 6.980 | **6.370** | 6.37 (v7.1_ep01) |
| speed MAE Waymo (m/s) | down | 1.127 | **0.8940** | 0.894 (v7.1_ep01) |
| speed MAE BDD video (m/s) | down | **1.930** | 1.944 | 1.93 (v7_ep18) |
| **camera** | | | | |
| horizon error (px @ native 224-px height) (!) | down | **4.450** | 6.063 | 4.45 (v7_ep18) |
| roll error (deg) (!) | down | **0.7430** | 0.9000 | 0.743 (v7_ep18) |
| focal log-error, synthetic seen zoom (%) | down | 26.350 | **14.323** | 14.32 (v7.1_ep01) |
| focal log-error, synthetic unseen zoom (%) | down | 66.660 | **38.465** | 38.47 (v7.1_ep01) |
| **brake** | | | | |
| brake ROC-AUC @0.5s | up | **0.9516** | 0.9333 | 0.9516 (v7_ep18) |
| brake ROC-AUC @1s | up | **0.9321** | 0.9106 | 0.9321 (v7_ep18) |
| brake ROC-AUC @2s | up | **0.9081** | 0.8879 | 0.9081 (v7_ep18) |
| brake PR-AUC (AP) @1s (!) | up | **0.3018** | 0.2380 | 0.3018 (v7_ep18) |
| brake ECE @1s (raw) | down | 0.0345 | **0.0264** | 0.0264 (v7.1_ep01) |
| brake Brier @1s (raw) | down | 0.0361 | **0.0358** | 0.03581 (v7.1_ep01) |
| abs(mean P / prevalence - 1) @1s (raw) | down | 0.7878 | **0.2706** | 0.2706 (v7.1_ep01) |
| brake ECE @1s (calibrated) (!) | down | **0.0115** | 0.0135 | 0.0115 (v7_ep18) |
| brake Brier @1s (calibrated) (!) | down | **0.0323** | 0.0337 | 0.03227 (v7_ep18) |
| abs(mean P / prevalence - 1) @1s (calibrated) | down | **0.0000** | **0.0000** | 0 (v7_ep18) |
| brake ROC-AUC @1s BDD video (IMU labels) | up | 0.9138 | **0.9203** | 0.9203 (v7.1_ep01) |
| decel MAE (m/s2) (!) | down | **0.2844** | 0.2931 | 0.2844 (v7_ep18) |


Within this group, latest (v7.1_ep01) worse than its best by more than 3%: distance AbsRel 10-20 m +77.5%, AP cyclist +69.2%, distance AbsRel 20-40 m +48.9%, depth AbsRel 0-10 m +40.6%, horizon error (px @ native 224-px height) +36.2%, distance AbsRel 0-10 m +31.0%, distance AbsRel (objects) +30.7%, depth AbsRel 10-20 m +30.2%, matched position error median (m) +28.3%, depth AbsRel (LiDAR px) +25.4%, brake PR-AUC (AP) @1s +21.1%, roll error (deg) +21.1%, brake ECE @1s (calibrated) +17.4%, matched position error mean (m) +15.8%, ego motion translation error (m/s) +13.8%, precision sign @IoU0.5 +13.1%, recall large h>48px +10.7%, depth AbsRel 20-40 m +9.0%, 120 s dead-reckon height drift, Waymo (m) +7.8%, pedestrian recall h16-48px +6.8% ... (+8 more)

### split `dev_subset`, eval call `trainquick`  - not comparable with the locked test table

| head | better | v7_ep25 | v7_ep26 | v7_ep27 | v7_ep28 | v7_ep29 | v7.1_ep01 | v7.1_ep02 | best |
|---|---|---|---|---|---|---|---|---|---|
| **detection** | | | | | | | | | |
| recall vehicle @IoU0.5 (!) | up | 0.6164 | 0.6137 | 0.6180 | 0.5964 | 0.6133 | 0.6207 | 0.5998 | 0.6455 (v7_ep24) |
| precision vehicle @IoU0.5 (!) | up | 0.6582 | 0.6526 | 0.6285 | **0.6889** | 0.6711 | 0.6028 | 0.6015 | 0.6889 (v7_ep28) |
| AP vehicle (!) | up | 0.5665 | 0.5481 | 0.5333 | 0.5477 | 0.5468 | 0.5571 | 0.5398 | 0.6 (v7_ep24) |
| recall pedestrian @IoU0.5 (!) | up | 0.5029 | 0.4948 | 0.5000 | 0.4242 | 0.4428 | 0.4171 | 0.5117 | 0.566 (v7_ep18) |
| precision pedestrian @IoU0.5 (!) | up | 0.6667 | 0.5357 | 0.6083 | 0.5149 | 0.5655 | 0.5182 | 0.5234 | 0.6699 (v7_ep16) |
| AP pedestrian (!) | up | 0.4365 | 0.4059 | 0.4191 | 0.3492 | 0.3696 | 0.3345 | 0.3757 | 0.4452 (v7_ep18) |
| recall cyclist @IoU0.5 (!) | up | 0.1250 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3333 (v7_ep21) |
| precision cyclist @IoU0.5 (!) | up | **1.000** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1 (v7_ep21) |
| AP cyclist (!) | up | 0.1333 | 0.0082 | 0.1375 | 0.1758 | 0.0122 | 0.0500 | 0.2500 | 0.3333 (v7_ep21) |
| recall sign @IoU0.5 (!) | up | 0.4301 | 0.4530 | 0.4733 | 0.4404 | **0.4952** | 0.4277 | 0.4082 | 0.4952 (v7_ep29) |
| precision sign @IoU0.5 (!) | up | 0.5263 | 0.4370 | 0.5124 | 0.4196 | 0.4952 | 0.3708 | 0.3260 | 0.5686 (v7_ep11) |
| AP sign (!) | up | 0.4192 | 0.3266 | **0.4591** | 0.3754 | 0.4488 | 0.3086 | 0.2837 | 0.4591 (v7_ep27) |
| recall all classes (!) | up | 0.5461 | 0.5376 | 0.5458 | 0.5298 | 0.5405 | 0.5294 | 0.5323 | 0.5723 (v7_ep24) |
| precision all classes (!) | up | **0.6484** | 0.6052 | 0.6122 | 0.6299 | 0.6372 | 0.5602 | 0.5491 | 0.6484 (v7_ep25) |
| mAP (!) | up | 0.3629 | 0.2692 | 0.3603 | 0.3820 | 0.3201 | 0.2581 | 0.3359 | 0.4327 (v7_ep21) |
| recall traffic light (BDD) (!) | up | 0.5417 | 0.4194 | 0.5455 | 0.6842 | 0.6154 | 0.3889 | 0.6061 | 0.75 (v7_ep21) |
| recall cone/barrier (!) | up | 0.0000 | 0.0000 | 0.0000 | 0.1667 | 0.0000 | 0.0000 | 0.0000 | 0.3333 (v7_ep16) |
| **small objects** | | | | | | | | | |
| recall small h<16px (!) | up | 0.4530 | 0.4552 | 0.4553 | 0.4473 | 0.4521 | 0.4601 | 0.4393 | 0.469 (v7_ep24) |
| recall mid h16-48px (!) | up | 0.6554 | 0.6648 | 0.7175 | 0.6568 | 0.6322 | 0.6110 | 0.6300 | 0.7207 (v7_ep24) |
| recall large h>48px (!) | up | 0.7500 | 0.6916 | 0.7215 | 0.7031 | 0.7864 | 0.6887 | 0.6968 | 0.8 (v7_ep12) |
| **distance** | | | | | | | | | |
| distance AbsRel (objects) (!) | down | 0.1264 | 0.1198 | **0.1131** | 0.1274 | 0.1239 | 0.1724 | 0.1570 | 0.1131 (v7_ep27) |
| **path / ego** | | | | | | | | | |
| path ADE (m) (!) | down | 24.264 | **21.884** | 28.942 | 25.144 | 24.521 | 45.154 | 47.030 | 21.88 (v7_ep26) |
| speed MAE Waymo (m/s) | down | 1.628 | **1.415** | 1.617 | 1.456 | 1.526 | 1.480 | 1.428 | 1.415 (v7_ep26) |
| **camera** | | | | | | | | | |
| horizon error (px @ native 224-px height) (!) | down | **2.579** | 3.503 | 4.181 | 4.397 | 4.419 | 4.990 | 6.203 | 2.579 (v7_ep25) |
| focal log-error, synthetic seen zoom (%) (!) | down | 1.955 | 2.170 | 1.963 | 2.455 | 2.221 | 13.216 | 9.737 | 1.932 (v7_ep23) |
| **brake** | | | | | | | | | |
| brake ROC-AUC @1s (!) | up | 0.9346 | 0.9963 | 0.9826 | **1.000** | 0.9706 | 0.9481 | 0.9668 | 1 (v7_ep24) |
| decel MAE (m/s2) (!) | down | 0.3820 | 0.3227 | 0.2932 | 0.2503 | 0.2797 | 0.4238 | 0.3947 | 0.2203 (v7_ep17) |
| **world heads (dev-subset)** | | | | | | | | | |
| keypoints PCK@0.1 (!) | up | 0.5708 | 0.5718 | 0.6528 | 0.6173 | **0.6814** | 0.5669 | 0.6549 | 0.6814 (v7_ep29) |
| keypoints PCK@0.2 | up | 0.9003 | 0.9084 | 0.9330 | 0.9378 | **0.9433** | 0.9120 | 0.9349 | 0.9433 (v7_ep29) |
| future latent cosine (raw) | up | 0.8707 | 0.8881 | 0.8799 | 0.8897 | 0.9074 | 0.8902 | 0.8850 | 0.9107 (v7_ep17) |
| future latent cosine minus copy baseline | up | 0.0025 | **0.0111** | 0.0094 | 0.0098 | 0.0058 | 0.0038 | 0.0061 | 0.0111 (v7_ep26) |
| share of windows beating copy (latent) (!) | up | 0.4286 | 0.5067 | 0.5333 | **0.5373** | 0.4000 | 0.4246 | 0.4425 | 0.5373 (v7_ep28) |
| future depth AbsRel: copy minus model (!) | up | **0.0812** | 0.0378 | 0.0490 | 0.0384 | 0.0282 | 0.0258 | 0.0356 | 0.0812 (v7_ep25) |
| occupancy IoU +1s minus copy baseline | up | -0.0032 | -0.0021 | -0.0020 | **0.0106** | -0.0019 | -0.0013 | 0.0041 | 0.0106 (v7_ep28) |
| occupancy IoU now (!) | up | 0.1880 | 0.2649 | 0.2014 | 0.2289 | 0.2552 | 0.2357 | 0.2456 | 0.2836 (v7_ep20) |
| splat PSNR same view (dB) (!) | up | 28.074 | 27.522 | 28.450 | 28.518 | 28.043 | 26.278 | 21.606 | 32.76 (v7_ep03) |
| splat PSNR temporal (dB) (!) | up | 23.318 | 21.034 | 21.121 | 22.222 | 20.865 | 20.967 | 17.938 | 27.08 (v7_ep04) |
| splat PSNR dynamic (dB) (!) | up | 20.089 | 16.605 | 16.813 | 22.282 | 18.842 | 19.512 | 19.502 | 26.78 (v7_ep03) |
| splat PSNR cross-camera (dB) (!) | up | 21.445 | 18.448 | 19.745 | 21.879 | 19.278 | 20.842 | 17.521 | 22.41 (v7_ep04) |
| splat PSNR behind (dB) (!) | up | 22.305 | 19.400 | 20.351 | 19.233 | 20.346 | 21.087 | 18.194 | 24.24 (v7_ep23) |
| splat depth AbsRel (!) | down | 0.2329 | 0.2249 | 0.2047 | 0.2222 | 0.1951 | 0.2273 | 0.2519 | 0.195 (v7_ep22) |


Within this group, latest (v7.1_ep02) worse than its best by more than 3%: focal log-error, synthetic seen zoom (%) +403.9%, horizon error (px @ native 224-px height) +140.5%, path ADE (m) +114.9%, recall cyclist @IoU0.5 +100.0%, precision cyclist @IoU0.5 +100.0%, recall cone/barrier +100.0%, share of windows beating copy (latent) +0.0948 abs, decel MAE (m/s2) +79.2%, future depth AbsRel: copy minus model +0.0456 abs, precision sign @IoU0.5 +42.7%, distance AbsRel (objects) +38.8%, AP sign +38.2%, splat PSNR same view (dB) +34.0%, splat PSNR temporal (dB) +33.8%, splat depth AbsRel +29.2%, splat PSNR dynamic (dB) +27.2%, AP cyclist +25.0%, splat PSNR behind (dB) +24.9%, mAP +22.4%, precision pedestrian @IoU0.5 +21.9% ... (+16 more)

### split `locked_test`, eval call `locked_test|unknown-shape`  - not comparable with the locked test table

Single record (v7.3): nothing to compare against yet.

| head | better | v7.3 | best |
|---|---|---|---|

### split `locked_test`, eval call `locked_test|v72call`  - not comparable with the locked test table

| head | better | v7_ep18 | v7.2 | best |
|---|---|---|---|---|
| **path / ego** | | | | |
| 120 s dead-reckon height drift, Waymo (m) | down | 1.472 | **0.9340** | 0.934 (v7.2) |
| composed motion chain end error (% of path) | down | 19.682 | **8.862** | 8.862 (v7.2) |
| **camera** | | | | |
| focal log-error, synthetic seen zoom (%) | down | 16.470 | **4.830** | 4.83 (v7.2) |
| **brake** | | | | |
| brake ROC-AUC @1s | up | **0.9058** | **0.9058** | 0.9058 (v7_ep18) |
| brake PR-AUC (AP) @1s | up | **0.5485** | **0.5485** | 0.5485 (v7_ep18) |
| brake ECE @1s (raw) | down | 0.0420 | **0.0113** | 0.01129 (v7.2) |
| brake Brier @1s (raw) | down | 0.0415 | **0.0343** | 0.03427 (v7.2) |
| abs(mean P / prevalence - 1) @1s (raw) | down | 0.7799 | **0.1691** | 0.1691 (v7.2) |


Within this group, latest (v7.2) worse than its best by more than 3%: none

### split `locked_test`, eval call `locked_test|waymo1573w|bddNonesNonev`  - not comparable with the locked test table

| head | better | v6 | v7_ep18 | best |
|---|---|---|---|---|
| **detection** | | | | |
| recall vehicle @IoU0.5 | up | 0.2361 | **0.5485** | 0.5485 (v7_ep18) |
| precision vehicle @IoU0.5 | up | **0.5643** | 0.5620 | 0.5643 (v6) |
| AP vehicle | up | 0.1980 | **0.4983** | 0.4983 (v7_ep18) |
| recall pedestrian @IoU0.5 | up | 0.0720 | **0.3895** | 0.3895 (v7_ep18) |
| precision pedestrian @IoU0.5 | up | 0.1627 | **0.5780** | 0.578 (v7_ep18) |
| AP pedestrian | up | 0.0304 | **0.3551** | 0.3551 (v7_ep18) |
| recall cyclist @IoU0.5 | up | 0.0053 | **0.0474** | 0.0474 (v7_ep18) |
| precision cyclist @IoU0.5 | up | 0.2500 | **0.9000** | 0.9 (v7_ep18) |
| AP cyclist | up | 0.0044 | **0.1314** | 0.1314 (v7_ep18) |
| recall sign @IoU0.5 | up | 0.0901 | **0.3510** | 0.351 (v7_ep18) |
| precision sign @IoU0.5 | up | 0.1328 | **0.4206** | 0.4206 (v7_ep18) |
| AP sign | up | 0.0385 | **0.3288** | 0.3288 (v7_ep18) |
| recall all classes | up | 0.1915 | **0.4963** | 0.4963 (v7_ep18) |
| precision all classes | up | 0.4280 | **0.5347** | 0.5347 (v7_ep18) |
| mAP | up | 0.0543 | **0.2673** | 0.2673 (v7_ep18) |
| recall cone/barrier | up | 0.0000 | **0.0205** | 0.0205 (v7_ep18) |
| **small objects** | | | | |
| recall small h<16px | up | 0.0659 | **0.4208** | 0.4208 (v7_ep18) |
| recall mid h16-48px | up | 0.3463 | **0.5961** | 0.5961 (v7_ep18) |
| recall large h>48px | up | 0.5855 | **0.7010** | 0.701 (v7_ep18) |
| pedestrian recall h<16px | up | 0.0035 | **0.2481** | 0.2481 (v7_ep18) |
| pedestrian recall h16-48px | up | 0.0987 | **0.4936** | 0.4936 (v7_ep18) |
| **detection** | | | | |
| sub-type accuracy (car/truck/moto/bike) | up | 0.8280 | **0.9818** | 0.9818 (v7_ep18) |
| **distance** | | | | |
| distance AbsRel (objects) | down | 0.1624 | **0.1058** | 0.1058 (v7_ep18) |
| distance AbsRel 0-10 m | down | 0.1717 | **0.1619** | 0.1619 (v7_ep18) |
| distance AbsRel 10-20 m | down | 0.1679 | **0.0998** | 0.0998 (v7_ep18) |
| distance AbsRel 20-40 m | down | 0.1859 | **0.1012** | 0.1012 (v7_ep18) |
| distance AbsRel 40+ m | down | 0.1218 | **0.1055** | 0.1055 (v7_ep18) |
| **depth** | | | | |
| depth AbsRel (LiDAR px) (!) | down | **0.1326** | 0.1884 | 0.1326 (v6) |
| depth delta<1.25 (!) | up | **0.8591** | 0.7757 | 0.8591 (v6) |
| depth AbsRel 0-10 m (!) | down | **0.1362** | 0.2546 | 0.1362 (v6) |
| depth AbsRel 10-20 m (!) | down | **0.1172** | 0.1581 | 0.1172 (v6) |
| depth AbsRel 20-40 m (!) | down | **0.1425** | 0.1704 | 0.1425 (v6) |
| depth AbsRel 40+ m (!) | down | **0.1629** | 0.1870 | 0.1629 (v6) |
| **object dims** | | | | |
| dims MAE vehicle (m, mean l/w/h) | down | 0.3653 | **0.2903** | 0.2903 (v7_ep18) |
| dims MAE pedestrian (m, mean l/w/h) (!) | down | **0.1160** | 0.1323 | 0.116 (v6) |
| dims MAE cyclist (m, mean l/w/h) | down | 0.3087 | **0.1790** | 0.179 (v7_ep18) |
| dims MAE sign (m, mean l/w/h) | down | 0.1610 | **0.1333** | 0.1333 (v7_ep18) |
| **3D position** | | | | |
| matched position error mean (m) | down | 5.099 | **4.461** | 4.461 (v7_ep18) |
| matched position error median (m) | down | 3.937 | **3.116** | 3.116 (v7_ep18) |
| relative velocity error (m/s) (!) | down | **1.077** | 1.555 | 1.077 (v6) |
| future position error +0.5s (m) (!) | down | **0.5780** | 0.6260 | 0.578 (v6) |
| future position error +1.0s (m) (!) | down | **1.166** | 1.248 | 1.166 (v6) |
| future position error +1.5s (m) (!) | down | **1.779** | 1.877 | 1.779 (v6) |
| **scene** | | | | |
| seg mIoU (Waymo) | up | 0.2158 | **0.3218** | 0.3218 (v7_ep18) |
| drivable IoU binary (Waymo) | up | 0.2710 | **0.9097** | 0.9097 (v7_ep18) |
| lane F1 @0.5 1-cell tolerance (Waymo) | up | 0.2503 | **0.4526** | 0.4526 (v7_ep18) |
| **near / huge objects** | | | | |
| recall objects within 10 m | up | 0.5415 | **0.6399** | 0.6399 (v7_ep18) |
| recall box height > 40% of frame (!) | up | **0.5747** | 0.5455 | 0.5747 (v6) |
| recall truncated (touching border) | up | 0.3206 | **0.4893** | 0.4893 (v7_ep18) |
| recall vehicle within 10 m | up | 0.5921 | **0.6565** | 0.6565 (v7_ep18) |
| recall vehicle box height > 40% of frame (!) | up | **0.5925** | 0.5509 | 0.5925 (v6) |
| recall vehicle truncated | up | 0.3551 | **0.5171** | 0.5171 (v7_ep18) |
| **path / ego** | | | | |
| path ADE (m) (!) | down | **1.160** | 2.159 | 1.16 (v6) |
| path FDE @3 s (m) (!) | down | **2.422** | 4.131 | 2.422 (v6) |
| ego motion translation error (m/s) (!) | down | **0.5500** | 1.071 | 0.55 (v6) |
| ego motion yaw-rate error (deg/s) (!) | down | **0.3380** | 0.7790 | 0.338 (v6) |
| ego dz bias, abs (m) | down | **0.0009** | 0.0016 | 0.0009 (v6) |
| ego pitch bias, abs (deg) (!) | down | **0.0063** | 0.1239 | 0.0063 (v6) |
| 120 s dead-reckon height drift, Waymo (m) (!) | down | **17.680** | 44.560 | 17.68 (v6) |
| 120 s dead-reckon tilt, Waymo (deg) (!) | down | **2.610** | 8.330 | 2.61 (v6) |
| speed MAE Waymo (m/s) (!) | down | **0.7173** | 1.183 | 0.7173 (v6) |
| **camera** | | | | |
| horizon error (px @ native 224-px height) (!) | down | **2.663** | 4.383 | 2.663 (v6) |
| roll error (deg) (!) | down | **0.5460** | 0.7370 | 0.546 (v6) |
| **brake** | | | | |
| brake ROC-AUC @0.5s | up | **0.9293** | 0.9129 | 0.9293 (v6) |
| brake ROC-AUC @1s | up | 0.9105 | **0.9130** | 0.913 (v7_ep18) |
| brake ROC-AUC @2s | up | 0.9090 | **0.9098** | 0.9098 (v7_ep18) |
| brake PR-AUC (AP) @1s | up | 0.4938 | **0.5425** | 0.5425 (v7_ep18) |
| brake ECE @1s (raw) (!) | down | **0.0424** | 0.0509 | 0.0424 (v6) |
| brake Brier @1s (raw) (!) | down | **0.0458** | 0.0502 | 0.04577 (v6) |
| abs(mean P / prevalence - 1) @1s (raw) (!) | down | **0.5502** | 0.8512 | 0.5502 (v6) |
| brake ECE @1s (calibrated) | down | 0.0074 | **0.0061** | 0.0061 (v7_ep18) |
| brake Brier @1s (calibrated) | down | 0.0406 | **0.0385** | 0.03852 (v7_ep18) |
| abs(mean P / prevalence - 1) @1s (calibrated) | down | **0.0000** | **0.0000** | 0 (v6) |
| decel MAE (m/s2) (!) | down | **0.2801** | 0.3230 | 0.2801 (v6) |


Within this group, latest (v7_ep18) worse than its best by more than 3%: 120 s dead-reckon tilt, Waymo (deg) +219.2%, 120 s dead-reckon height drift, Waymo (m) +152.0%, ego motion yaw-rate error (deg/s) +130.5%, ego pitch bias, abs (deg) +117.6%, ego motion translation error (m/s) +94.7%, depth AbsRel 0-10 m +86.9%, path ADE (m) +86.1%, path FDE @3 s (m) +70.6%, speed MAE Waymo (m/s) +65.0%, horizon error (px @ native 224-px height) +64.6%, abs(mean P / prevalence - 1) @1s (raw) +54.7%, relative velocity error (m/s) +44.4%, depth AbsRel (LiDAR px) +42.1%, roll error (deg) +35.0%, depth AbsRel 10-20 m +34.9%, brake ECE @1s (raw) +20.0%, depth AbsRel 20-40 m +19.6%, decel MAE (m/s2) +15.3%, depth AbsRel 40+ m +14.8%, dims MAE pedestrian (m, mean l/w/h) +14.1% ... (+7 more)

### split `locked_test`, eval call `locked_test|waymo3056w|bdd600s679v`  - not comparable with the locked test table

Single record (v7.5): nothing to compare against yet.

| head | better | v7.5 | best |
|---|---|---|---|
| **detection** | | | |
| recall vehicle @IoU0.5 | up | **0.5456** | 0.5456 (v7.5) |
| precision vehicle @IoU0.5 | up | **0.5632** | 0.5632 (v7.5) |
| AP vehicle | up | **0.4972** | 0.4972 (v7.5) |
| recall pedestrian @IoU0.5 | up | **0.3929** | 0.3929 (v7.5) |
| precision pedestrian @IoU0.5 | up | **0.5895** | 0.5895 (v7.5) |
| AP pedestrian | up | **0.3600** | 0.36 (v7.5) |
| recall cyclist @IoU0.5 | up | **0.0347** | 0.0347 (v7.5) |
| precision cyclist @IoU0.5 | up | **0.8667** | 0.8667 (v7.5) |
| AP cyclist | up | **0.1187** | 0.1187 (v7.5) |
| recall sign @IoU0.5 | up | **0.3436** | 0.3436 (v7.5) |
| precision sign @IoU0.5 | up | **0.4162** | 0.4162 (v7.5) |
| AP sign | up | **0.3215** | 0.3215 (v7.5) |
| recall all classes | up | **0.4944** | 0.4944 (v7.5) |
| precision all classes | up | **0.5368** | 0.5368 (v7.5) |
| mAP | up | **0.2634** | 0.2634 (v7.5) |
| recall cone/barrier | up | **0.0167** | 0.0167 (v7.5) |
| **small objects** | | | |
| recall small h<16px | up | **0.4189** | 0.4189 (v7.5) |
| recall mid h16-48px | up | **0.5950** | 0.595 (v7.5) |
| recall large h>48px | up | **0.6977** | 0.6977 (v7.5) |
| pedestrian recall h<16px | up | **0.2564** | 0.2564 (v7.5) |
| pedestrian recall h16-48px | up | **0.4951** | 0.4951 (v7.5) |
| **detection** | | | |
| sub-type accuracy (car/truck/moto/bike) | up | **0.9832** | 0.9832 (v7.5) |
| **distance** | | | |
| distance AbsRel (objects) | down | **0.1062** | 0.1062 (v7.5) |
| distance AbsRel 0-10 m | down | **0.1595** | 0.1595 (v7.5) |
| distance AbsRel 10-20 m | down | **0.1002** | 0.1002 (v7.5) |
| distance AbsRel 20-40 m | down | **0.1030** | 0.103 (v7.5) |
| distance AbsRel 40+ m | down | **0.1051** | 0.1051 (v7.5) |
| **depth** | | | |
| depth AbsRel (LiDAR px) | down | **0.1188** | 0.1188 (v7.5) |
| depth delta<1.25 | up | **0.8787** | 0.8787 (v7.5) |
| depth AbsRel 0-10 m | down | **0.0980** | 0.098 (v7.5) |
| depth AbsRel 10-20 m | down | **0.1125** | 0.1125 (v7.5) |
| depth AbsRel 20-40 m | down | **0.1339** | 0.1339 (v7.5) |
| depth AbsRel 40+ m | down | **0.1614** | 0.1614 (v7.5) |
| **object dims** | | | |
| dims MAE vehicle (m, mean l/w/h) | down | **0.2893** | 0.2893 (v7.5) |
| dims MAE pedestrian (m, mean l/w/h) | down | **0.1317** | 0.1317 (v7.5) |
| dims MAE cyclist (m, mean l/w/h) | down | **0.1860** | 0.186 (v7.5) |
| dims MAE sign (m, mean l/w/h) | down | **0.1357** | 0.1357 (v7.5) |
| **3D position** | | | |
| matched position error mean (m) | down | **4.471** | 4.471 (v7.5) |
| matched position error median (m) | down | **3.120** | 3.12 (v7.5) |
| relative velocity error (m/s) | down | **1.555** | 1.555 (v7.5) |
| future position error +0.5s (m) | down | **0.6250** | 0.625 (v7.5) |
| future position error +1.0s (m) | down | **1.250** | 1.25 (v7.5) |
| future position error +1.5s (m) | down | **1.874** | 1.874 (v7.5) |
| **scene** | | | |
| seg mIoU (Waymo) | up | **0.3223** | 0.3223 (v7.5) |
| seg mIoU (BDD) | up | **0.2725** | 0.2725 (v7.5) |
| drivable IoU binary (Waymo) | up | **0.9070** | 0.907 (v7.5) |
| lane F1 @0.5 1-cell tolerance (Waymo) | up | **0.5347** | 0.5347 (v7.5) |
| **near / huge objects** | | | |
| recall objects within 10 m | up | **0.6271** | 0.6271 (v7.5) |
| recall box height > 40% of frame | up | **0.5426** | 0.5426 (v7.5) |
| recall truncated (touching border) | up | **0.4878** | 0.4878 (v7.5) |
| recall vehicle within 10 m | up | **0.6486** | 0.6486 (v7.5) |
| recall vehicle box height > 40% of frame | up | **0.5470** | 0.547 (v7.5) |
| recall vehicle truncated | up | **0.5125** | 0.5125 (v7.5) |
| **path / ego** | | | |
| path ADE (m) | down | **1.755** | 1.755 (v7.5) |
| path FDE @3 s (m) | down | **3.491** | 3.491 (v7.5) |
| ego motion translation error (m/s) | down | **1.065** | 1.065 (v7.5) |
| ego motion yaw-rate error (deg/s) | down | **0.7720** | 0.772 (v7.5) |
| ego dz bias, abs (m) | down | **0.0013** | 0.0013 (v7.5) |
| ego pitch bias, abs (deg) | down | **0.1239** | 0.1239 (v7.5) |
| 120 s dead-reckon height drift, Waymo (m) | down | **44.560** | 44.56 (v7.5) |
| 120 s dead-reckon tilt, Waymo (deg) | down | **8.330** | 8.33 (v7.5) |
| 120 s dead-reckon height drift, BDD video (m) | down | **39.500** | 39.5 (v7.5) |
| 120 s dead-reckon tilt, BDD video (deg) | down | **6.980** | 6.98 (v7.5) |
| speed MAE Waymo (m/s) | down | **0.9562** | 0.9562 (v7.5) |
| speed MAE BDD video (m/s) | down | **3.101** | 3.101 (v7.5) |
| **camera** | | | |
| horizon error (px @ native 224-px height) | down | **3.449** | 3.449 (v7.5) |
| roll error (deg) | down | **0.3290** | 0.329 (v7.5) |
| focal log-error, synthetic seen zoom (%) | down | **16.163** | 16.16 (v7.5) |
| focal log-error, synthetic unseen zoom (%) | down | **54.775** | 54.77 (v7.5) |
| **brake** | | | |
| brake ROC-AUC @0.5s | up | **0.9239** | 0.9239 (v7.5) |
| brake ROC-AUC @1s | up | **0.9124** | 0.9124 (v7.5) |
| brake ROC-AUC @2s | up | **0.9063** | 0.9063 (v7.5) |
| brake PR-AUC (AP) @1s | up | **0.5435** | 0.5435 (v7.5) |
| brake ECE @1s (raw) | down | **0.0144** | 0.0144 (v7.5) |
| brake Brier @1s (raw) | down | **0.0376** | 0.03764 (v7.5) |
| abs(mean P / prevalence - 1) @1s (raw) | down | **0.2240** | 0.224 (v7.5) |
| brake ECE @1s (calibrated) | down | **0.0198** | 0.0198 (v7.5) |
| brake Brier @1s (calibrated) | down | **0.0414** | 0.04142 (v7.5) |
| abs(mean P / prevalence - 1) @1s (calibrated) | down | **0.3438** | 0.3438 (v7.5) |
| brake ROC-AUC @1s BDD video (IMU labels) | up | **0.9138** | 0.9138 (v7.5) |
| decel MAE (m/s2) | down | **0.3187** | 0.3187 (v7.5) |

### split `locked_test`, eval call `locked_test|waymo495w|bddNonesNonev`  - not comparable with the locked test table

| head | better | v7_ep18-sub | v7.4-A | v7.4-B | v7.4-C | best |
|---|---|---|---|---|---|---|
| **depth** | | | | | | |
| depth AbsRel (LiDAR px) | down | 0.1843 | 0.1242 | 0.1231 | **0.1225** | 0.1225 (v7.4-C) |
| depth AbsRel 0-10 m (!) | down | 0.2247 | **0.0920** | 0.0959 | 0.0968 | 0.09203 (v7.4-A) |
| depth AbsRel 10-20 m | down | 0.1611 | 0.1152 | 0.1143 | **0.1129** | 0.1129 (v7.4-C) |
| depth AbsRel 20-40 m | down | 0.1782 | 0.1513 | 0.1484 | **0.1480** | 0.148 (v7.4-C) |
| depth AbsRel 40+ m | down | 0.1908 | 0.1770 | 0.1669 | **0.1651** | 0.1651 (v7.4-C) |
| **path / ego** | | | | | | |
| path ADE (m) | down | 2.289 | 1.825 | 1.783 | **1.750** | 1.75 (v7.4-C) |
| path FDE @3 s (m) | down | 4.326 | **3.441** | 3.532 | 3.508 | 3.441 (v7.4-A) |
| speed MAE Waymo (m/s) | down | 1.605 | 0.7753 | 0.7309 | **0.7101** | 0.7101 (v7.4-C) |


Within this group, latest (v7.4-C) worse than its best by more than 3%: depth AbsRel 0-10 m +5.2%

### split `val202`, eval call `val202|waymo6243w|bdd2000s2124v`  - not comparable with the locked test table

| head | better | v5 | v6 | best |
|---|---|---|---|---|
| **detection** | | | | |
| recall vehicle @IoU0.5 | up | 0.3874 | **0.4404** | 0.4404 (v6) |
| precision vehicle @IoU0.5 | up | 0.5596 | **0.6245** | 0.6245 (v6) |
| recall pedestrian @IoU0.5 | up | 0.1332 | **0.1474** | 0.1474 (v6) |
| precision pedestrian @IoU0.5 | up | 0.2903 | **0.3093** | 0.3093 (v6) |
| AP pedestrian | up | - | **0.0952** | 0.0952 (v6) |
| recall cyclist @IoU0.5 | up | 0.0234 | **0.0534** | 0.0534 (v6) |
| precision cyclist @IoU0.5 | up | 0.6667 | **0.8444** | 0.8444 (v6) |
| recall sign @IoU0.5 | up | 0.0426 | **0.0784** | 0.0784 (v6) |
| precision sign @IoU0.5 | up | 0.1014 | **0.1207** | 0.1207 (v6) |
| AP sign | up | - | **0.0267** | 0.0267 (v6) |
| recall all classes | up | 0.2797 | **0.3200** | 0.32 (v6) |
| precision all classes | up | 0.4681 | **0.4893** | 0.4893 (v6) |
| mAP | up | - | **0.1499** | 0.1499 (v6) |
| recall traffic light (BDD) | up | 0.0074 | **0.0898** | 0.0898 (v6) |
| **small objects** | | | | |
| recall small h<16px | up | - | **0.1301** | 0.1301 (v6) |
| recall mid h16-48px | up | - | **0.3969** | 0.3969 (v6) |
| recall large h>48px | up | - | **0.6952** | 0.6952 (v6) |
| pedestrian recall h<16px | up | - | **0.0194** | 0.0194 (v6) |
| pedestrian recall h16-48px | up | - | **0.2005** | 0.2005 (v6) |
| **distance** | | | | |
| distance AbsRel (objects) | down | 0.1716 | **0.1564** | 0.1564 (v6) |
| distance AbsRel 0-10 m | down | 0.2144 | **0.1793** | 0.1793 (v6) |
| distance AbsRel 10-20 m | down | 0.1768 | **0.1513** | 0.1513 (v6) |
| distance AbsRel 20-40 m | down | 0.1937 | **0.1812** | 0.1812 (v6) |
| distance AbsRel 40+ m | down | 0.1191 | **0.1178** | 0.1178 (v6) |
| **depth** | | | | |
| depth AbsRel (LiDAR px) | down | 0.1315 | **0.1310** | 0.131 (v6) |
| depth delta<1.25 | up | 0.8567 | **0.8604** | 0.8604 (v6) |
| depth AbsRel 0-10 m (!) | down | **0.1307** | 0.1390 | 0.1307 (v5) |
| depth AbsRel 10-20 m | down | 0.1141 | **0.1109** | 0.1109 (v6) |
| depth AbsRel 20-40 m | down | 0.1456 | **0.1425** | 0.1425 (v6) |
| depth AbsRel 40+ m | down | 0.1698 | **0.1643** | 0.1643 (v6) |
| **3D position** | | | | |
| relative velocity error (m/s) | down | 1.012 | **1.009** | 1.009 (v6) |
| future position error +0.5s (m) | down | 0.4660 | **0.4630** | 0.463 (v6) |
| future position error +1.0s (m) | down | **0.8600** | 0.8660 | 0.86 (v5) |
| future position error +1.5s (m) | down | **1.262** | 1.277 | 1.262 (v5) |
| **scene** | | | | |
| seg mIoU (BDD) | up | 0.2668 | **0.2965** | 0.2965 (v6) |
| drivable mIoU 3-class (BDD) | up | 0.7363 | **0.7617** | 0.7617 (v6) |
| lane F1 @0.5 exact (BDD) | up | 0.5937 | **0.6103** | 0.6103 (v6) |
| lane F1 @0.5 1-cell tolerance (BDD) | up | 0.8021 | **0.8153** | 0.8153 (v6) |
| traffic light colour accuracy (BDD) | up | 0.6760 | **0.7317** | 0.7317 (v6) |
| **path / ego** | | | | |
| path ADE (m) | down | 1.030 | **1.018** | 1.018 (v6) |
| path FDE @3 s (m) | down | 2.191 | **2.171** | 2.171 (v6) |
| speed MAE Waymo (m/s) | down | 0.7183 | **0.6278** | 0.6278 (v6) |
| speed MAE BDD video (m/s) | down | 1.843 | **1.828** | 1.828 (v6) |
| speed MAE BDD static (m/s) | down | 3.198 | **3.034** | 3.034 (v6) |
| **camera** | | | | |
| horizon error (px @ native 224-px height) | down | 2.781 | **2.756** | 2.756 (v6) |
| roll error (deg) | down | 0.5540 | **0.5410** | 0.541 (v6) |
| **brake** | | | | |
| brake ROC-AUC @0.5s | up | 0.9245 | **0.9262** | 0.9262 (v6) |
| brake ROC-AUC @1s | up | 0.9021 | **0.9039** | 0.9039 (v6) |
| brake ROC-AUC @2s | up | **0.8904** | 0.8897 | 0.8904 (v5) |
| brake PR-AUC (AP) @1s | up | 0.4560 | **0.4630** | 0.463 (v6) |
| brake ECE @1s (raw) (!) | down | **0.0293** | 0.0345 | 0.0293 (v5) |
| brake Brier @1s (raw) (!) | down | **0.0371** | 0.0384 | 0.03706 (v5) |
| abs(mean P / prevalence - 1) @1s (raw) (!) | down | **0.3203** | 0.4456 | 0.3203 (v5) |
| decel MAE (m/s2) | down | 0.2850 | **0.2807** | 0.2807 (v6) |
| **world heads (dev-subset)** | | | | |
| future latent cosine (raw) | up | **0.9207** | 0.9190 | 0.9207 (v5) |


Within this group, latest (v6) worse than its best by more than 3%: abs(mean P / prevalence - 1) @1s (raw) +39.1%, brake ECE @1s (raw) +17.7%, depth AbsRel 0-10 m +6.4%, brake Brier @1s (raw) +3.6%

## Records (provenance)

| tag | model | checkpoint | epoch | split | eval call | source file | heads |
|---|---|---|---|---|---|---|---|
| v7_ep18 | v7 | ema_ep18.pt | 18 | dev | dev|waymo477w|bdd600s679v | eval/results/fcw/world_gt/scoreboard/raw/v7_1_base_v7.json | 73 |
| v7.1_ep01 | v7.1 | ema_ep01.pt | 1 | dev | dev|waymo477w|bdd600s679v | eval/results/fcw/world_gt/scoreboard/raw/v7_1_val_ep01.json | 74 |
| v7_ep01 | v7 | step500 | 1 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 26 |
| v7_ep02 | v7 | step1395 | 2 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 31 |
| v7_ep03 | v7 | step1895 | 3 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 32 |
| v7_ep04 | v7 | step2395 | 4 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 32 |
| v7_ep05 | v7 | step2895 | 5 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 31 |
| v7_ep06 | v7 | step3395 | 6 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 32 |
| v7_ep07 | v7 | step3895 | 7 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 32 |
| v7_ep08 | v7 | step4478 | 8 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 34 |
| v7_ep09 | v7 | step4978 | 9 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 34 |
| v7_ep10 | v7 | step5478 | 10 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 34 |
| v7_ep11 | v7 | step6472 | 11 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 38 |
| v7_ep12 | v7 | step7343 | 12 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep13 | v7 | step7843 | 13 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep14 | v7 | step8343 | 14 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep15 | v7 | step8843 | 15 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep16 | v7 | step9343 | 16 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep17 | v7 | step9843 | 17 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 40 |
| v7_ep18 | v7 | step10343 | 18 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 40 |
| v7_ep19 | v7 | step10843 | 19 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep20 | v7 | step11343 | 20 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep21 | v7 | step11843 | 21 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep22 | v7 | step12343 | 22 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 38 |
| v7_ep23 | v7 | step12843 | 23 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep24 | v7 | step13343 | 24 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep25 | v7 | step13843 | 25 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep26 | v7 | step14343 | 26 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep27 | v7 | step14843 | 27 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep28 | v7 | step15343 | 28 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7_ep29 | v7 | step15843 | 29 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_run_metrics.jsonl | 41 |
| v7.1_ep01 | v7.1 | step500 | 1 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_1_run_metrics.jsonl | 41 |
| v7.1_ep02 | v7.1 | step1000 | 2 | dev_subset | trainquick | eval/results/fcw/world_gt/scoreboard/raw/v7_1_run_metrics.jsonl | 41 |
| v7.3 | v7.3 | - | - | locked_test | locked_test|unknown-shape | eval/results/fcw/world_gt/scoreboard/raw/v73_test.json | 0 |
| v7_ep18 | v7.ep18 | - | - | locked_test | locked_test|v72call | eval/results/fcw/world_gt/scoreboard/raw/v72_results_072649.json | 8 |
| v7.2 | v7.2 | - | - | locked_test | locked_test|v72call | eval/results/fcw/world_gt/scoreboard/raw/v72_results_072649.json | 8 |
| v6 | v6 | ema_ep10.pt | 10 | locked_test | locked_test|waymo1573w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_det_nlt.json | 74 |
| v7_ep18 | v7 | ema_ep18.pt | 18 | locked_test | locked_test|waymo1573w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_det_nlt.json | 74 |
| v5 | v5 | ema_ep08.pt | 8 | locked_test | locked_test|waymo3056w|bdd2400s2059v | eval/results/fcw/world_gt/scoreboard/raw/v7_1_step0_step0.json | 78 |
| v6 | v6 | ema_ep10.pt | 10 | locked_test | locked_test|waymo3056w|bdd2400s2059v | eval/results/fcw/world_gt/scoreboard/raw/v7_1_step0_step0.json | 79 |
| v7_ep18 | v7 | ema_ep18.pt | 18 | locked_test | locked_test|waymo3056w|bdd2400s2059v | eval/results/fcw/world_gt/scoreboard/raw/v7_1_step0_step0.json | 81 |
| v7.3 | v7.3 | ema_ep18.pt | 18 | locked_test | locked_test|waymo3056w|bdd2400s2059v | eval/results/fcw/world_gt/scoreboard/raw/v73_probe_test.json | 7 |
| v7.5 | v7.5 | v7_5.pt | 18 | locked_test | locked_test|waymo3056w|bdd600s679v | eval/results/fcw/world_gt/scoreboard/raw/v75_eval_v75.json | 81 |
| v7_ep18-sub | v7 | - | - | locked_test | locked_test|waymo495w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_tracker_v7_ep18-sub.json | 8 |
| v7.4-A | v7.4 | - | - | locked_test | locked_test|waymo495w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_tracker_v7.4-A.json | 8 |
| v7.4-B | v7.4 | - | - | locked_test | locked_test|waymo495w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_tracker_v7.4-B.json | 8 |
| v7.4-C | v7.4 | - | - | locked_test | locked_test|waymo495w|bddNonesNonev | eval/results/fcw/world_gt/scoreboard/raw/v74_tracker_v7.4-C.json | 8 |
| v5 | v5 | last.pt | 8 | val202 | val202|waymo6243w|bdd2000s2124v | eval/results/fcw/world_gt/final/v5_final.json | 47 |
| v6 | v6 | last.pt | 10 | val202 | val202|waymo6243w|bdd2000s2124v | eval/results/fcw/world_gt/final/v6_final.json | 55 |
