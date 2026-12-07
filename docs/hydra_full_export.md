# Hydra full export (v7_ep18 trunk, all phone heads) to Core ML

Script: `src/multihead/convert_hydra_full.py` (one process per resolution; needs torch + coremltools; python 3.12 venv, torch 2.15 CPU, coremltools 9.0 worked).
Checkpoint: `edge/v75/v7_5.pt` = full v7_ep18 EMA state (fp16, every trunk head) + `ckpt['v75']` (v7.3 private depth decoder, focal head, v7.5 private speed/decel/horizon/roll/path3 heads, Platt brake calibration). No Drive download was needed.
Packages (not in git): `hydra_full_r1.mlpackage`, `hydra_full_r2.mlpackage`.

## Packages
| res | encoder input | package | Mac CPU_ONLY | Mac ALL (ANE) | Mac CPU_AND_GPU |
|---|---|---|---|---|---|
| 2 (training res) | 448x768 (x2 up-sample inside the graph) | 79.8 MB | 3.02 s median | not measured (ANE compile of the 10.7k-token graph hung the Mac) | 0.91 s |
| 1 (comparison) | 224x384 | 73.5 MB | 0.47 s | 0.23 s | not measured |
Mac numbers are a rough guide on a heavily loaded Mac (load average 40-110 during the runs). **Unverified on phone.** Still to measure: ANE vs GPU vs CPU predict time at res 2 on the iPhone 15 Pro (res 2 has 10752 tokens, attention is quadratic: it may fall off the ANE), peak memory, and thermal behaviour over 60 s.

**Important quality finding:** the model was trained at res 2. Res 1 on the same weights gives near-zero agreement with YOLO on a real clip (table in hydra_h2h.md) = res 1 is NOT usable for detection; it only serves latency comparison. The shipped `hydra_v75_fp16.mlpackage` self-check says res 1, so it was converted at the wrong resolution for its trunk (the old converter's path3 conv head also approximates the 28x48 map at res 1). Use res 2.

## Input
`frames`: float16 [1, 3, 16, 224, 384], RGB 0..255, **16 frames at 10 fps (0.1 s apart, last frame = now)**. This is the Waymo geometry the metric heads (path, speed, decel, ego-motion) were trained on (eval/fcw/hydra/gt_pack_waymo.py); world.py's FPS = 8 is a dead constant.
Canvas: centred 3:2 crop of the camera frame, resized to 384x256 (area), rows 16..240 kept (the same as HydraPathModel.waymoCanvas). Detection and segmentation heads saw this and the BDD 16:9 canvas, so either works for them. Normalisation (ImageNet mean/std) and the x2 up-sample (res 2) are inside the model. Static photo = the same frame 16 times.

## Outputs (res 2 sizes; res 1 differs only in the dense map size, 56x96 instead of 112x192)
| name | shape | meaning |
|---|---|---|
| `det` | [64, 29] fp16 | top-64 peaks (3x3 max-pool NMS done in-graph, best class per cell), sorted by score descending. Filter score >= 0.3 in the app. Columns below |
| `depth` | [1,28,48] | metric depth in metres (exp of log depth; v7.3 private decoder, dev AbsRel 0.1105), grid cell = 8 px of the 224x384 canvas |
| `seg` | [1,112,192] | class index 0..19 (float): cityscapes 19 ids (road, sidewalk, building, wall, fence, pole, traffic light, traffic sign, vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle) + 19 = cone/barrier. Stride-4 grid of the canvas |
| `drivable` | [1,112,192] | 0 background, 1 direct (own lane), 2 alternative |
| `lane` | [1,112,192] | lane-marking probability (head trained with pos_weight 8: use threshold ~0.5, calibrated to the eval code) |
| `lane_type` | [1,112,192] | BDD lane_cat - 1: 0 crosswalk, 1 double other, 2 double white, 3 double yellow, 4 road curb, 5 single other, 6 single white, 7 single yellow; only meaningful where lane > thr |
| `path3` | [5,2] | ego future path, metres, x forward, y RIGHT, at t = 0.5, 1, 1.5, 2, 3 s (v7.5 conv head) |
| `path_img` | [5,2] | same path as image points (x,y 0..1 of the canvas) for drawing |
| `speed` | [1] | m/s | 
| `brake` | [3] | Platt-calibrated P(firm brake, decel > 1.5 m/s2, starting within 0.5 / 1 / 2 s) |
| `decel` | [1] | predicted peak deceleration m/s2 over next 2 s |
| `horizon` | [1] | horizon row, 0..1 of the canvas height (224) |
| `roll` | [1] | rad |
| `focal` | [1] | fu / 384 (canvas width units), v7c focal head |
| `motion` | [6] | ego motion over the next 1 s: tx ty tz (m), roll pitch yaw (rad) (gt_data euler convention; BDD only supervised fwd + yaw) |
| `scene` | [7] | probabilities: weather (clear, cloudy, rain, snow_fog) then time of day (day, night, dawn_dusk) |

### `det` columns (per row)
0 score; 1 class id (0 vehicle, 1 pedestrian, 2 cyclist, 3 sign, 4 light, 5 cone_barrier); 2-5 box x1,y1,x2,y2 (0..1 of the 224x384 canvas; to get photo coordinates y_frame = (y*224 + 16)/256 (share of the frame height; x is a share of the 3:2 crop)); 6 distance m; 7 lateral offset m (+ right, per training label); 8 P(enters the ego corridor); 9 loom (d ln w / dt, 1/s); 10 z (height, m); 11-13 velocity xyz (m/s, relative, camera-aligned axes as in the Waymo labels: unverified); 14-16 dims length,width,height (m); 17-18 heading (sin, cos) -> atan2(col17, col18); 19-22 sub-type logits (car, truck_bus, motorbike, bicycle; argmax, vehicle/cyclist only); 23-26 traffic-light colour probabilities (off, red, green, yellow; only read for class 4); 27-28 cell x, y index on the 192x112 grid (res 1: 96x56).
Not exported on purpose: Gaussian splats, BEV occupancy, latent/keypoint/future-depth heads, per-object future boxes and fut3d/acceleration (training/render heads).

## Parity vs PyTorch (fp32), Core ML CPU_ONLY, 2 real clips (Waymo-render clip and own dashcam)
Max abs / max rel (rel = abs / (|ref| + 1e-3), so tiny-valued outputs look large); index maps as pixel agreement; det compared on rows with score > 0.3 matched by class+cell.
| head | res 2 | res 1 |
|---|---|---|
| det rows matched / confident | 2/2, 8/10 (max box+metric col abs 2.7, score abs 0.037) | 1/1, 3/3 (0.78, 0.003) |
| depth (m, ref max 95 / 189) | 9.0 abs (rel 0.29, far range), 2.9 | 3.8 (0.083), 1.8 |
| seg / drivable / lane_type agreement | 0.969-0.987 / 0.933-0.992 / 0.978-0.987 | 0.991-0.997 / 0.988-0.996 / 0.993-0.995 |
| lane prob | 0.13 abs | 0.033 |
| path3 (m) | 0.34 / 0.33 abs | 0.06 / 0.46 |
| speed (m/s) | 0.16 / 0.21 | 0.04 / 0.007 |
| brake | 0.021 / 0.0025 | 0.003 / 0.001 |
| decel, horizon, roll, focal | 0.07, 0.0009, 0.0003, 0.011 | 0.02, 0.0003, 0.0002, 0.0015 |
| motion, scene | 0.13, 0.0015 | 0.06, 0.0004 |
fp16 error is clearly larger at res 2 (long attention). Not checked: whether the fp16 drift moves task metrics (needs labels). If it matters, try fp32 attention or a mixed-precision export.

## Not done
Phone timing, ANE acceptance of the res-2 graph, memory and thermals were never measured. Only the Mac numbers above exist.
