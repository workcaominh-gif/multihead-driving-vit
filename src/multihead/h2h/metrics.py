"""Shared metrics for the hydra-vs-app head-to-head: one implementation, applied to both models' outputs."""
import numpy as np


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(dets, gts, thr=0.5):
    """dets [(score, box)], gts [box] -> (tp flags in score order, n_gt_matched). Greedy one-to-one, score order."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][0]); used = set(); tp = []
    for i in order:
        best, bj = thr, None
        for j, g in enumerate(gts):
            if j in used: continue
            v = iou(dets[i][1], g)
            if v >= best: best, bj = v, j
        if bj is not None: used.add(bj)
        tp.append(bj is not None)
    return [dets[i][0] for i in order], tp, len(used)


def ap_recall(per_frame, thr=0.5, score_min=0.0):
    """per_frame: list of (dets [(score, box)], gts [box]) for ONE class group -> dict(AP, recall@score_min, precision@score_min, n_gt, n_det)."""
    sc, tp, n_gt, hit = [], [], 0, 0
    for dets, gts in per_frame:
        dets = [d for d in dets]; s, t, m = match(dets, gts, thr)
        sc += s; tp += t; n_gt += len(gts)
        hit += sum(1 for ss, tt in zip(s, t) if tt and ss >= score_min)
    if not n_gt: return dict(AP=float("nan"), recall=float("nan"), precision=float("nan"), n_gt=0, n_det=len(sc))
    o = np.argsort(-np.array(sc)) if sc else []
    t = np.array(tp, float)[o] if sc else np.array([])
    ctp = np.cumsum(t); prec = ctp / np.arange(1, len(t) + 1) if len(t) else np.array([]); rec = ctp / n_gt if len(t) else np.array([])
    ap = 0.0
    if len(t):
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]; ap = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    kept = [(a, b) for a, b in zip(sc, tp) if a >= score_min]
    return dict(AP=round(ap, 4), recall=round(hit / n_gt, 4), precision=round(sum(b for _, b in kept) / max(1, len(kept)), 4), n_gt=n_gt, n_det=len(kept))


if __name__ == "__main__":      # self-check on synthetic data
    pf = [([(0.9, [0, 0, 1, 1]), (0.8, [5, 5, 6, 6])], [[0, 0, 1, 1], [9, 9, 10, 10]])]
    r = ap_recall(pf); assert abs(r["AP"] - 0.5) < 1e-6 and r["recall"] == 0.5, r; print("ok", r)
