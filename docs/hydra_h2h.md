# Hydra vs the app's current models: head-to-head

Harness: `src/multihead/h2h/` (`metrics.py` shared AP/recall at IoU 0.5, `det_agreement.py` label-free, `labeled_eval.py` labelled, needs BDD val shards). Mac CPU_ONLY.

## Verdict table
| function | hydra (full export) | current app model | winner | n / data | caveats |
|---|---|---|---|---|---|
| detection accuracy (BDD labels, IoU 0.5 AP + recall) | NOT MEASURED | BDD100K_YOLO26n/s NOT MEASURED | none | none: no labelled BDD/Waymo data on the machine | needs BDD val shards, see fetch below |
| lanes / drivable vs TwinLiteMedium | NOT MEASURED | | none | | same |
| path / speed vs OpenpilotVision | NOT MEASURED | | none | no Waymo/nuScenes ego GT local | |
| horizon / roll vs app estimator | skipped | | | | estimator not portable to the Mac harness (not investigated; unverified) |
| traffic-light colour | NOT MEASURED (scoreboard BDD acc 0.8218 for v7_ep18, from head_scoreboard.md, not re-measured) | none (new feature) | n/a | | |
| detection agreement only (not accuracy) | see below | | | own Ho Chi Minh City dashcam, 19 windows, 20 s | not ground truth |

Label-free agreement, own Ho Chi Minh City dashcam clip (`own 5-minute drive`, 10-30 s, 19 windows at 8 fps), hydra res 2, hydra score >= 0.3, YOLO score >= 0.4, IoU 0.5, class groups vehicle/pedestrian/cyclist/sign/light. Each row is one model scored against the other as pseudo-reference:
| group | hydra recall of YOLO26n boxes | hydra recall of YOLO26s boxes | YOLO26n recall of hydra boxes | YOLO26s recall of hydra boxes | refs n (26n/26s/hydra) |
|---|---|---|---|---|---|
| vehicle | 0.74 | 0.71 | 0.60 | 0.61 | 95 / 100 / 116 |
| pedestrian | 1.00 | 0.67 | 0.11 | 0.13 | 5 / 9 / 46 (hydra fires far more, YOLO misses them or hydra false-positives: undecidable without labels) |
| sign | 0.38 | 0.29 | 0.16 | 0.21 | 8 / 14 / 19 |
| cyclist, light | 0 | 0 | | | hydra returned no cyclist/light above 0.3 in this clip |
Reading: on vehicles the two families agree on about 60-74% of boxes, i.e. they are broadly the same on the dominant class. This says nothing about who is more accurate. Res 1 hydra: vehicle recall vs YOLO 0.04-0.05 (res 1 is unusable, trained at res 2). A Waymo clip I first tried was a rendered visualisation video (side panels, overlays), so its rows were discarded.
Mac latency per call (CPU_ONLY, median, loaded Mac): hydra r2 ~2.4 s, hydra r1 0.43 s, YOLO26n 37 ms, YOLO26s 71 ms (each YOLO call = one frame; hydra consumes a 16-frame window and also produces every other head). Only the phone timing counts.

## Run the labelled comparison later
Needed: 2 BDD val static shards, each `bdds_vNNNN.ann.npz` + `bdds_vNNNN.jpg` (300 photos, ~7 MB JPEG + npz), from Drive `data/world_gt/full/bdd_val/` (not reachable from the Mac/this session).
```
# with an rclone remote 'gdrive' set up for that Drive:
rclone copy "gdrive:khoang-cach-fcw/world_gt/full/bdd_val" ~/bdd_val --include "bdds_v000[01].*"
# or from a Colab session with Drive mounted:
colab download data/world_gt/full/bdd_val/bdds_v0000.ann.npz ~/bdd_val/bdds_v0000.ann.npz   # and .jpg, and bdds_v0001.*
python eval/fcw/hydra/h2h/labeled_eval.py --hydra hydra_full_r2.mlpackage --models <dir with the YOLO26 Core ML models> \
  --shard ~/bdd_val/bdds_v0000 --shard ~/bdd_val/bdds_v0001 --max 500 --out docs/hydra_h2h_labeled.json
```
`labeled_eval.py` scores detection AP/recall per class group (hydra, YOLO26n, YOLO26s), drivable IoU and lane F1 (hydra vs TwinLiteMedium) and hydra traffic-light colour accuracy with the same code for every model. **It has not been run on real shards** (written against docs/full_shard_format.md; expect small fixes). TwinLite output is thresholded at 0.5 assuming probabilities (unverified). For path/speed vs OpenpilotVision a Waymo or nuScenes ego-motion source is also needed; none is local.
