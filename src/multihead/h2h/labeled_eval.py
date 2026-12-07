#!/usr/bin/env python3
"""Labelled head-to-head on BDD100K static shards (world_gt/full/bdd_val/bdds_vNNNN.ann.npz + .jpg, docs/full_shard_format.md).
Every model sees the SAME photo and is scored with the SAME code (metrics.py).  Hydra input = the shard canvas (16:9 photo 384x216 on rows 4..220, replicate pad) repeated 16x (static photo, as in training);
YOLO26n/s get the photo letterboxed to 960x544, TwinLite resized to 640x384.
  python labeled_eval.py --hydra hydra_full_r2.mlpackage --models <ios Models dir> --shard bdds_v0000 [--shard ...] --max 500 --out res.json
Scored: detection AP@0.5 + recall per class group (hydra vs YOLO26n vs YOLO26s); drivable binary IoU (hydra vs TwinLiteMedium); lane F1 (1-cell tolerance on the 56x96 label grid; hydra vs TwinLiteMedium); traffic-light colour accuracy (hydra only).
"""
import argparse, io, json, os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M
import det_agreement as D

CAT_GROUP = {0: "vehicle", 1: "vehicle", 2: "vehicle", 6: "vehicle", 4: "pedestrian", 9: "cyclist", 5: "cyclist", 7: "sign", 8: "light"}   # raw BDD cat -> group (train / rider-less 'bike' = cyclist)


def load(shard):
    z = np.load(shard + ".ann.npz", allow_pickle=False); blob = open(shard + ".jpg", "rb").read(); off = z["jpg_off"]
    return z, [Image.open(io.BytesIO(blob[int(off[i]):int(off[i + 1])])).convert("RGB") for i in range(len(off) - 1)]


def canvas(img):
    a = np.asarray(img.resize((384, 216), Image.BOX))
    return np.concatenate([np.repeat(a[:1], 4, 0), a, np.repeat(a[-1:], 4, 0)], 0)          # 224 x 384 x 3


def f1_tol(pred, gt, tol=1):
    from scipy.ndimage import binary_dilation
    st = np.ones((2 * tol + 1, 2 * tol + 1), bool)
    pd, gd = binary_dilation(pred, st), binary_dilation(gt, st)
    return int((pred & gd).sum()), int(pred.sum()), int((gt & pd).sum()), int(gt.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hydra", required=True); ap.add_argument("--models", required=True); ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--max", type=int, default=500); ap.add_argument("--hthr", type=float, default=0.3); ap.add_argument("--ythr", type=float, default=0.25); ap.add_argument("--out")
    a = ap.parse_args()
    import coremltools as ct
    CU = ct.ComputeUnit.CPU_ONLY
    H = ct.models.MLModel(a.hydra, compute_units=CU)
    Y = {n: ct.models.MLModel(os.path.join(a.models, f"BDD100K_YOLO26{n}.mlpackage"), compute_units=CU) for n in ("n", "s")}
    TW = ct.models.MLModel(os.path.join(a.models, "TwinLiteMedium.mlpackage"), compute_units=CU)
    det = {(m, g): [] for m in ("hydra", "yolo26n", "yolo26s") for g in ("vehicle", "pedestrian", "cyclist", "sign", "light")}
    drv = {"hydra": np.zeros(2), "twinlite": np.zeros(2)}; lane = {"hydra": np.zeros(4), "twinlite": np.zeros(4)}; lcm = np.zeros((4, 4), int); n = 0
    for sh in a.shard:
        z, imgs = load(sh)
        objx, ooff = z["objx"], z["objx_off"]
        for i, img in enumerate(imgs):
            if n >= a.max: break
            rows = objx[ooff[i]:ooff[i + 1]]
            gts = {}
            for r in rows:
                g = CAT_GROUP.get(int(r[2]))
                if g: gts.setdefault(g, []).append([r[4], (r[5] * 224 - 4) / 216, r[6], (r[7] * 224 - 4) / 216])        # canvas 0..1 -> photo 0..1
            clip = np.repeat(canvas(img)[None], 16, 0)
            r = H.predict({"frames": np.ascontiguousarray(clip.transpose(3, 0, 1, 2)[None]).astype(np.float16)})
            hd = {}
            for q in np.asarray(r["det"], np.float64):
                if q[0] < 0.05: continue
                hd.setdefault(D.HYDRA_CLASSES[int(q[1])], []).append((float(q[0]), [q[2], (q[3] * 224 - 4) / 216, q[4], (q[5] * 224 - 4) / 216]))
                # traffic-light colour: det row of class 4 matched to a GT light box
            fr = np.asarray(img.resize((960, 540), Image.BOX))
            dets = {"hydra": hd, "yolo26n": D.yolo_dets(Y["n"], fr, 0.05), "yolo26s": D.yolo_dets(Y["s"], fr, 0.05)}
            for m in dets:
                for g in ("vehicle", "pedestrian", "cyclist", "sign", "light"):
                    det[(m, g)].append((dets[m].get(g, []), gts.get(g, [])))
            for q in np.asarray(r["det"], np.float64):                                             # light colour accuracy: hydra light rows vs GT light boxes (cat 8, colour col 11)
                if int(q[1]) == 4 and q[0] >= a.hthr:
                    b = [q[2], (q[3] * 224 - 4) / 216, q[4], (q[5] * 224 - 4) / 216]
                    best = max(((M.iou(b, [x[4], (x[5] * 224 - 4) / 216, x[6], (x[7] * 224 - 4) / 216]), x) for x in rows if int(x[2]) == 8 and x[11] > 0), key=lambda t: t[0], default=(0, None))
                    if best[0] >= 0.5: lcm[int(best[1][11]), int(np.argmax(q[23:27]))] += 1                # GT 1 red 2 green 3 yellow; hydra index 0 off 1 red 2 green 3 yellow
            if z["drv_ok"][i]:
                gd = z["drv"][i] > 0
                hp = (np.asarray(r["drivable"])[0][::2, ::2] if np.asarray(r["drivable"]).shape[-1] == 192 else np.asarray(r["drivable"])[0]) > 0        # 56x96
                tw = TW.predict({"image": Image.fromarray(fr).resize((640, 384))})
                tp_ = np.asarray(tw["drivable"])[0]; tp_ = np.asarray(Image.fromarray((tp_ > 0.5).astype(np.uint8) * 255).resize((96, 56), Image.NEAREST)) > 0
                for k, p in (("hydra", hp), ("twinlite", tp_)):
                    drv[k] += [int((p & gd).sum()), int((p | gd).sum())]
            if z["lane_ok"][i]:
                gl = z["lane"][i] > 0
                lp = np.asarray(r["lane"])[0]; lp = lp[::2, ::2] if lp.shape[-1] == 192 else lp
                tw = TW.predict({"image": Image.fromarray(fr).resize((640, 384))}); tl = np.asarray(tw["lane"])[0]
                tl = np.asarray(Image.fromarray((tl > 0.5).astype(np.uint8) * 255).resize((96, 56), Image.NEAREST)) > 0
                for k, p in (("hydra", lp > 0.5), ("twinlite", tl)):
                    lane[k] += f1_tol(p, gl)
            n += 1
    res = dict(n_images=n, shards=a.shard, det=[], drivable_iou={k: round(float(v[0] / max(v[1], 1)), 4) for k, v in drv.items()}, lane_f1_tol1={}, traffic_light_colour=dict(n=int(lcm.sum()), acc=round(float(np.trace(lcm[1:, 1:]) / max(lcm[1:].sum(), 1)), 4), confusion_rows_gt_cols_pred=lcm.tolist()))
    for k, v in lane.items():
        p, r_ = v[0] / max(v[1], 1), v[2] / max(v[3], 1); res["lane_f1_tol1"][k] = round(float(2 * p * r_ / max(p + r_, 1e-9)), 4)
    for (m, g), pf in det.items():
        res["det"].append(dict(model=m, group=g, **M.ap_recall(pf, 0.5, score_min=a.hthr if m == "hydra" else a.ythr)))
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
