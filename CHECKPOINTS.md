# Checkpoints

No weights are stored in git. Nothing is in `release/` either (see the licence reason below).

## v7.5 bundle (gated)

| field | value |
|---|---|
| file | `v7_5.pt` |
| size | 86,648,780 bytes (86.6 MB) |
| sha256 | `68392507682b7828e7620b7efd4bc868bcdff6932c3a55d97a1a070762235fe5` |
| format | PyTorch pickle. fp16 EMA state of the v7 epoch-18 trunk with every trunk head, plus `ckpt['v75']`: the v7.3 private depth decoder, the focal head, the private speed / decel / horizon / roll / path3 heads and a Platt calibration of the brake logits |
| what it is | The final model of the multi-head ViT-S: one video trunk (VideoMAE V2 ViT-S, 16 frames at 10 fps, 448x768 input) and all heads in one file. Composition and the dev score used to pick each head are in `docs/v7_5_manifest.json` |
| trained on | Waymo Open Dataset (camera + LiDAR ground truth) and BDD100K |
| local source | `edge/v75/v7_5.pt` in the private research repo (not published) |
| publishable | **No, not directly.** Gated: available on Hugging Face after confirming Waymo Open Dataset registration (the gated repo is set up by the repo owner; link to be added here). Reason: the weights are derived from Waymo Open Dataset data, which is licensed for non-commercial use only. |
| use restriction | The weights may not be used to operate a vehicle or as a safety function. Research use only. |

Other checkpoints that exist only on the owner's cloud storage (not on this Mac, listed from notes, unverified): per-epoch EMA files for v2 (18 epochs), v3 (12), v5 (8), v6 (10), v7 (29), v7.1 (2), each about 62-65 MB, and `v7_5_C.pt` (90 MB). Same licence status: gated, on request.

## Not provided

- The gen0 initialisation (a VideoMAE V2 ViT-S checkpoint trained further in a separate collision-warning project). Training from the public VideoMAE V2 ViT-S weights is the intended route; the exact gen0 file is not included.
- Core ML packages `hydra_full_r1.mlpackage` (73.5 MB) and `hydra_full_r2.mlpackage` (79.8 MB). They were built from the same Waymo-derived weights, so the same gate applies, and they are not on this Mac (unverified).
- Slim fp16 safetensors: not made. The file is below 100 MB and gated, so no slim copy was prepared in this extraction (no torch install was available on the machine, so loading could not be verified here).
