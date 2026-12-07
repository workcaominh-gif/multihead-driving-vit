#!/usr/bin/env python3
"""Hydra (full Core ML) vs BDD100K_YOLO26n/s on the SAME video frames, Mac CPU, no labels needed.

NOT an accuracy test (no ground truth on this Mac): each model is scored against the other as pseudo-reference, per class group, IoU 0.5.
A model that does worse here is not necessarily worse on labelled data; use labeled_eval.py (same metrics.py) once BDD/Waymo labels are available.
  python det_agreement.py --hydra hydra_full_r2.mlpackage --models ../../../../ios/DistanceCamera/Models --video clip.mp4 --start 3 --dur 20 --out res.json
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

YOLO_NAMES = ["person", "rider", "car", "truck", "bus", "train", "motor", "bike", "traffic light", "traffic sign"]
GROUP_OF_YOLO = {0: "pedestrian", 1: "cyclist", 2: "vehicle", 3: "vehicle", 4: "vehicle", 6: "vehicle", 7: "cyclist", 8: "light", 9: "sign"}
HYDRA_CLASSES = ["vehicle", "pedestrian", "cyclist", "sign", "light", "cone_barrier"]


def frames(video, start, dur, fps=8):
    """-> uint8 [N,540,960,3] decoded at 8 fps (the hydra training rate)."""
    b = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", video, "-vf", f"fps={fps},scale=960:540:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, 540, 960, 3)


def yolo_dets(model, fr, thr=0.05, nms=0.5):
    """fr uint8 540x960x3 -> {group: [(score, [x1,y1,x2,y2] in 0..1 of the 16:9 frame)]}; letterbox 2 px top/bottom to 960x544."""
    im = Image.new("RGB", (960, 544), (114, 114, 114)); im.paste(Image.fromarray(fr), (0, 2))
    o = list(model.predict({"image": im}).values())[0][0]                      # 14 x 10710
    cxywh, sc = o[:4].T, o[4:].T
    cls, s = sc.argmax(1), sc.max(1)
    out = {}
    for c, g in GROUP_OF_YOLO.items():
        m = (cls == c) & (s >= thr)
        b = np.stack([cxywh[m, 0] - cxywh[m, 2] / 2, cxywh[m, 1] - cxywh[m, 3] / 2, cxywh[m, 0] + cxywh[m, 2] / 2, cxywh[m, 1] + cxywh[m, 3] / 2], 1)
        b = np.stack([b[:, 0] / 960, (b[:, 1] - 2) / 540, b[:, 2] / 960, (b[:, 3] - 2) / 540], 1)
        out.setdefault(g, []).extend(nms_(list(zip(s[m].tolist(), b.tolist())), nms))
    return out


def nms_(d, thr):
    d = sorted(d, key=lambda x: -x[0]); keep = []
    for s, b in d:
        if all(M.iou(b, k[1]) < thr for k in keep): keep.append((s, b))
    return keep


def hydra_dets(model, clip, thr=0.05):
    """clip uint8 [16,540,960,3] -> same structure, boxes in 0..1 of the 16:9 frame (canvas rows 4..220 of 224 undone)."""
    x = np.stack([np.asarray(Image.fromarray(f).resize((384, 216), Image.BOX)) for f in clip])          # 16 216 384 3
    x = np.concatenate([np.repeat(x[:, :1], 4, 1), x, np.repeat(x[:, -1:], 4, 1)], 1)                     # 16 224 384 3
    r = model.predict({"frames": np.ascontiguousarray(x.transpose(3, 0, 1, 2)[None]).astype(np.float16)})
    det = np.asarray(r["det"], np.float64)
    out = {}
    for q in det:
        if q[0] < thr: continue
        b = [q[2], (q[3] * 224 - 4) / 216, q[4], (q[5] * 224 - 4) / 216]
        out.setdefault(HYDRA_CLASSES[int(q[1])], []).append((float(q[0]), [float(v) for v in b]))
    return out, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hydra", required=True); ap.add_argument("--models", required=True); ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=20); ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--hthr", type=float, default=0.3); ap.add_argument("--ythr", type=float, default=0.4); ap.add_argument("--out")
    a = ap.parse_args()
    import coremltools as ct
    H = ct.models.MLModel(a.hydra, compute_units=ct.ComputeUnit.CPU_ONLY)
    Y = {n: ct.models.MLModel(os.path.join(a.models, f"BDD100K_YOLO26{n}.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY) for n in ("n", "s")}
    fr = frames(a.video, a.start, a.dur)
    ends = list(range(15, len(fr), a.stride))
    acc = {(who, ref, g): [] for who in ("hydra", "yolo26n", "yolo26s") for ref in ("yolo26n", "yolo26s", "hydra") for g in ("vehicle", "pedestrian", "cyclist", "sign", "light") if who != ref}
    lat = {"hydra": [], "yolo26n": [], "yolo26s": []}
    for e in ends:
        t = time.time(); hd, _ = hydra_dets(H, fr[e - 15:e + 1]); lat["hydra"].append(time.time() - t)
        dets = {"hydra": hd}
        for n in ("n", "s"):
            t = time.time(); dets[f"yolo26{n}"] = yolo_dets(Y[n], fr[e]); lat[f"yolo26{n}"].append(time.time() - t)
        thr = {"hydra": a.hthr, "yolo26n": a.ythr, "yolo26s": a.ythr}
        for (who, ref, g) in acc:
            d = [x for x in dets[who].get(g, [])]
            r = [b for s, b in dets[ref].get(g, []) if s >= thr[ref]]
            acc[(who, ref, g)].append((d, r))
    res = dict(n_windows=len(ends), video=os.path.basename(a.video), start=a.start, dur=a.dur, hydra_thr=a.hthr, yolo_ref_thr=a.ythr, rows=[],
               mac_ms_median={k: round(1000 * float(np.median(v)), 1) for k, v in lat.items()})
    for (who, ref, g), pf in acc.items():
        r = M.ap_recall(pf, 0.5, score_min=thr[who] if False else (a.hthr if who == "hydra" else a.ythr))
        res["rows"].append(dict(model=who, reference=ref, group=g, **r))
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
