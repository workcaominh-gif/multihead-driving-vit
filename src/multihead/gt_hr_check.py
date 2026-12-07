"""Alignment check of the HR sidecars: boxes drawn on the 224x384 frame and the 448x768 frame side by side + numeric LR-vs-down-sampled-HR agreement.
  python gt_hr_check.py ROOT OUT.png     (picks 2 Waymo + 2 BDD static + 1 BDD video shard that already have a .hr.npz)"""
import glob
import os
import sys

import cv2
import numpy as np

root, outp = sys.argv[1], sys.argv[2]


def load(ann, hr_cam=1, frame=None):
    base = ann[:-8]
    z = np.load(ann)
    h = np.load(base + ".hr.npz")
    n = len(z["jpg_off"]) - 1
    f = n // 2 if frame is None else frame
    sfx = ".jpg" if hr_cam == 1 else f".c{hr_cam}.jpg"
    off = z["jpg_off"] if hr_cam == 1 else z[f"c{hr_cam}_jpg_off"]
    k = "jpg_off_hr" if hr_cam == 1 else f"c{hr_cam}_jpg_off_hr"
    rd = lambda p, o, i: cv2.imdecode(np.frombuffer(open(p, "rb").read()[int(o[i]):int(o[i + 1])], np.uint8), cv2.IMREAD_COLOR)  # noqa: E731
    return z, rd(base + sfx, off, f), rd(base + ".hr" + sfx, h[k], f), f


def boxes_waymo(z, f, cam=1):
    b = z["cbox"]
    b = b[(b[:, 0] == f) & (b[:, 1] == cam)]
    return [(r[5], r[6], r[7], r[8]) for r in b]


def boxes_bdd(z, f):
    b = z["objx"]
    b = b[b[:, 0] == f]
    return [(r[4], r[5], r[6], r[7]) for r in b if r[2] in (0, 1, 2, 4, 5, 6, 7, 8, 9)]


def draw(im, bxs):
    im = im.copy()
    h, w = im.shape[:2]
    for x1, y1, x2, y2 in bxs:
        cv2.rectangle(im, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 0), max(1, w // 384))
    return im


def stats(lr, hr):
    d = cv2.resize(hr, (lr.shape[1], lr.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = lambda a: cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)  # noqa: E731
    (sx, sy), _ = cv2.phaseCorrelate(g(lr), g(d))
    return float(np.abs(lr.astype(np.float32) - d).mean()), (sx, sy)


rows, lines = [], []
pick = []
for pat, kind in (("waymo_train*", "w"), ("waymo_val*", "w"), ("bdd_train*", "bs"), ("bdd_val*", "bs"), ("bdd_train*", "bv")):
    for a in sorted(glob.glob(os.path.join(root, pat, "*.ann.npz"))):
        n = os.path.basename(a)
        if not os.path.exists(a[:-8] + ".hr.npz"):
            continue
        if kind == "bv" and not n.startswith("bddv_"):
            continue
        if kind == "bs" and not n.startswith("bdds_"):
            continue
        if kind in ("w",) and not n[0].isdigit() and not n[0].isalnum():
            continue
        pick.append((a, kind))
        break
for a, kind in pick:
    for cam in ((1, 2, 3) if kind == "w" and os.path.exists(a[:-8] + ".hr.c2.jpg") else (1,)):
        fr = None
        if kind == "bs":                                                     # the photo with the most det boxes
            xo = np.load(a)["objx"]
            fr = int(np.bincount(xo[:, 0].astype(int)).argmax()) if len(xo) else 7
        z, lr, hr, f = load(a, cam, fr)
        bx = boxes_waymo(z, f, cam) if kind == "w" else boxes_bdd(z, f) if kind == "bs" else []
        l2 = cv2.resize(draw(lr, bx), (768, 448), interpolation=cv2.INTER_NEAREST)
        h2 = draw(hr, bx)
        d, sh = stats(lr, hr)
        lines.append(f"{os.path.basename(a)[:-8]} cam{cam} frame {f}: LR {lr.shape[:2]} HR {hr.shape[:2]} boxes {len(bx)} meanabs(LR,down(HR))={d:.1f} phase-shift(px of LR)=({sh[0]:+.2f},{sh[1]:+.2f})")
        t = np.concatenate([l2, h2], 1)
        cv2.putText(t, lines[-1][:110], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(t, "LR 224x384 (shown 2x nearest)", (6, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(t, "HR 448x768", (774, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        rows.append(t)
cv2.imwrite(outp, np.concatenate(rows, 0))
print("\n".join(lines))
