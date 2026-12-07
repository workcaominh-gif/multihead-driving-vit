"""Per-head tracking scoreboard for the multi-head driving perception model.

Why: v7 regressed depth AbsRel 41% vs v6 (0.133 -> 0.188) and nobody noticed, because heads were not tracked across versions.

  python head_tracker.py --add FILE --tag NAME --split locked_test      ingest one eval JSON / metrics.jsonl (re-adding the same tag+split+call replaces it)
  python head_tracker.py --report                                      rewrite docs/head_scoreboard.md and scoreboard/head_scoreboard.json
  python head_tracker.py --add FILE --tag NAME --split locked_test --report    both

Rules
 * Every record carries model/version, checkpoint, epoch, split (locked_test | dev | dev_subset | val202 | ...), eval call and source file.
 * Records are comparable only when split AND eval call (same windows / drives / stride) are identical. Everything else is printed as "not comparable".
 * OFF TRACK = a head whose latest version is more than 3% worse than its best version in the same comparable group, or a head with no metric at all.
Accepted files: gt_eval7.py output (waymo_test / waymo_dev / bdd), step0.json (one file with several runs), v5/v6 *_final.json (waymo / bdd),
metrics.jsonl of a training run (one record per epoch, quick dev subset), v72_train.py results_*.json (brake_test / focal_test / motion_chain_test).
Unknown JSON falls back to the same head catalog on the top-level object.
"""
import argparse, json, math, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SB_JSON = os.path.join(REPO, "results/scoreboard/head_scoreboard.json")
SB_MD = os.path.join(REPO, "docs/head_scoreboard.md")
TOL = 0.03          # relative tolerance before a head is OFF TRACK
REF_SPLIT = "locked_test"


# ------------------------------------------------------------------ catalog
class Ctx:
    """W = waymo section, B = bdd section, M = flat per-epoch metrics dict, X = extra normalised dict."""

    def __init__(self, W=None, B=None, M=None):
        self.r = {"W": W or {}, "B": B or {}, "M": M or {}}

    def g(self, *paths):
        for p in paths:
            root, _, rest = p.partition("/")
            d = self.r[root]
            for k in rest.split("/"):
                d = d.get(k) if isinstance(d, dict) else None
                if d is None:
                    break
            if isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
                d = sum(d) / len(d)
            if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d):
                return float(d)
        return None


def mean_of(c, paths):
    v = [c.g(p) for p in paths]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def ratio_gap(c, mp, rate):
    m, r = c.g(mp), c.g(rate)
    return None if m is None or not r else abs(m / r - 1)


def diff(c, a, b, sign=1):
    x, y = c.g(a), c.g(b)
    return None if x is None or y is None else sign * (x - y)


def absv(c, *p):
    v = c.g(*p)
    return None if v is None else abs(v)


HEADS = []   # (id, group, label, dir, fn, opts)


def H(id, group, label, dirn, fn, **o):
    HEADS.append((id, group, label, dirn, fn, o))


P = lambda *p: (lambda c: c.g(*p))
CLS = [("vehicle", "car"), ("pedestrian", None), ("cyclist", "bicycle"), ("sign", None)]
for cl, alt in CLS:
    w = [f"W/objects/by_class/{cl}/recall"] + ([f"W/objects/by_class/{alt}/recall"] if alt else []) + [f"M/recall_{cl}"]
    H(f"det_recall_{cl}", "detection", f"recall {cl} @IoU0.5", "max", P(*w))
    w = [f"W/objects/by_class/{cl}/precision"] + ([f"W/objects/by_class/{alt}/precision"] if alt else []) + [f"M/det_precision_{cl}"]
    H(f"det_prec_{cl}", "detection", f"precision {cl} @IoU0.5", "max", P(*w))
    H(f"det_ap_{cl}", "detection", f"AP {cl}", "max", P(f"W/detection_v6/by_class/{cl}/ap", f"M/det_ap_{cl}"))
H("det_recall_all", "detection", "recall all classes", "max", P("W/objects/recall_iou50", "M/det_recall"))
H("det_prec_all", "detection", "precision all classes", "max", P("W/objects/precision_iou50", "M/det_precision"))
H("det_map", "detection", "mAP", "max", P("W/detection_v6/map", "M/det_map"))
H("det_recall_light", "detection", "recall traffic light (BDD)", "max", P("B/static/objects/by_class/light/recall", "M/recall_light"))
H("det_recall_cone", "detection", "recall cone/barrier", "max", P("W/objects/by_class/cone_barrier/recall", "M/recall_cone_barrier"))
for nm, k in (("small h<16px", "h<16px"), ("mid h16-48px", "h16-48px"), ("large h>48px", "h>48px")):
    H(f"det_recall_{k}", "small objects", f"recall {nm}", "max", P(f"W/detection_v6/recall_by_size/{k}/recall", f"M/det_recall_{k}"))
H("det_recall_ped_small", "small objects", "pedestrian recall h<16px", "max", P("W/detection_v6/recall_by_size_class/h<16px/pedestrian/recall"))
H("det_recall_ped_mid", "small objects", "pedestrian recall h16-48px", "max", P("W/detection_v6/recall_by_size_class/h16-48px/pedestrian/recall"))
H("det_subtype_acc", "detection", "sub-type accuracy (car/truck/moto/bike)", "max", P("W/subtype/accuracy"))
H("dist_absrel", "distance", "distance AbsRel (objects)", "min", P("W/distance/absrel", "M/dist_absrel"))
for r in ("0-10", "10-20", "20-40", "40+"):
    H(f"dist_absrel_{r}", "distance", f"distance AbsRel {r} m", "min", P(f"W/distance/absrel_by_range/{r}"))
H("depth_absrel", "depth", "depth AbsRel (LiDAR px)", "min", P("W/depth/absrel"))
H("depth_d125", "depth", "depth delta<1.25", "max", P("W/depth/delta125"))
for r in ("0-10", "10-20", "20-40", "40+"):
    H(f"depth_absrel_{r}", "depth", f"depth AbsRel {r} m", "min", P(f"W/depth/by_range/{r}/absrel"))
for cl, _ in CLS:
    H(f"dims_mae_{cl}", "object dims", f"dims MAE {cl} (m, mean l/w/h)", "min", P(f"W/dims_by_class/{cl}/mae_m"))
H("pos_err_mean", "3D position", "matched position error mean (m)", "min", P("W/position_error_matched/all/mean_m"))
H("pos_err_median", "3D position", "matched position error median (m)", "min", P("W/position_error_matched/all/median_m"))
H("vel_err", "3D position", "relative velocity error (m/s)", "min", P("W/rel_velocity_err_ms"))
for h in ("+0.5s", "+1.0s", "+1.5s"):
    H(f"fut_pos_{h}", "3D position", f"future position error {h} (m)", "min", P(f"W/future_pos_err_m/{h}"))
H("seg_miou_waymo", "scene", "seg mIoU (Waymo)", "max", P("W/seg/miou"))
H("seg_miou_bdd", "scene", "seg mIoU (BDD)", "max", P("B/static/seg/miou"))
H("drivable_bdd", "scene", "drivable mIoU 3-class (BDD)", "max", P("B/static/drivable/miou_3class"))
H("drivable_waymo", "scene", "drivable IoU binary (Waymo)", "max", P("W/drivable_binary_waymo/iou"))
H("lane_f1_bdd", "scene", "lane F1 @0.5 exact (BDD)", "max", P("B/static/lane/by_threshold/thr0.5/f1"))
H("lane_f1_tol_bdd", "scene", "lane F1 @0.5 1-cell tolerance (BDD)", "max", P("B/static/lane/by_threshold/thr0.5/f1_tol1cell"))
H("lane_f1_tol_waymo", "scene", "lane F1 @0.5 1-cell tolerance (Waymo)", "max", P("W/lane/by_threshold/thr0.5/f1_tol1cell"))
H("traffic_light_acc", "scene", "traffic light colour accuracy (BDD)", "max", P("B/static/traffic_light/accuracy"))
for k, lab in (("within_10m", "objects within 10 m"), ("box_height_gt_40pct_frame", "box height > 40% of frame"), ("truncated_touching_border", "truncated (touching border)"),
               ("vehicle_within_10m", "vehicle within 10 m"), ("vehicle_box_height_gt_40pct", "vehicle box height > 40% of frame"), ("vehicle_truncated", "vehicle truncated")):
    H(f"det_recall_nlt_{k}", "near / huge objects", f"recall {lab}", "max", P(f"W/detection_v6/recall_near_large_truncated/{k}/recall"))
H("path_ade", "path / ego", "path ADE (m)", "min", P("W/path/ade_m", "M/path_ade_px"))
H("path_fde", "path / ego", "path FDE @3 s (m)", "min", P("W/path/fde_m_at_3s"))
H("ego_trans_err", "path / ego", "ego motion translation error (m/s)", "min", P("W/ego_motion/trans_err_ms"))
H("ego_yaw_err", "path / ego", "ego motion yaw-rate error (deg/s)", "min", P("W/ego_motion/yaw_rate_err_degs"))
H("ego_dz_bias", "path / ego", "ego dz bias, abs (m)", "min", lambda c: absv(c, "W/ego_motion/dz_bias_m"), floor=0.05)
H("ego_pitch_bias", "path / ego", "ego pitch bias, abs (deg)", "min", lambda c: absv(c, "W/ego_motion/pitch_bias_deg"), floor=0.1)
H("ego_drift_h_waymo", "path / ego", "120 s dead-reckon height drift, Waymo (m)", "min", P("W/ego_motion/dead_reckon_120s/height_drift_m_median", "W/motion_chain/vertical_abs_end_median"))
H("ego_drift_tilt_waymo", "path / ego", "120 s dead-reckon tilt, Waymo (deg)", "min", P("W/ego_motion/dead_reckon_120s/tilt_deg_median"))
H("ego_drift_h_bdd", "path / ego", "120 s dead-reckon height drift, BDD video (m)", "min", P("B/video/ego_motion/dead_reckon_120s/height_drift_m_median"))
H("ego_drift_tilt_bdd", "path / ego", "120 s dead-reckon tilt, BDD video (deg)", "min", P("B/video/ego_motion/dead_reckon_120s/tilt_deg_median"))
H("ego_chain_err_pct", "path / ego", "composed motion chain end error (% of path)", "min", P("W/motion_chain/end_err_pct_path_median"))
H("speed_mae_waymo", "path / ego", "speed MAE Waymo (m/s)", "min", P("W/speed_mae_ms", "M/speed_mae"))
H("speed_mae_bdd_video", "path / ego", "speed MAE BDD video (m/s)", "min", P("B/video/speed_mae_ms"))
H("speed_mae_bdd_static", "path / ego", "speed MAE BDD static (m/s)", "min", P("B/static/speed_mae_ms"))
H("horizon_err", "camera", "horizon error (px @ native 224-px height)", "min", P("W/horizon_err_px", "M/horizon_err_px"))
H("roll_err", "camera", "roll error (deg)", "min", P("W/roll_err_deg"))
H("focal_synth_seen", "camera", "focal log-error, synthetic seen zoom (%)", "min",
  lambda c: mean_of(c, [f"W/focal_heldout_zoom/{z}/median_log_err_pct" for z in ("0.7", "1.0", "1.4")]) or c.g("M/focal_err_pct"))
H("focal_synth_unseen", "camera", "focal log-error, synthetic unseen zoom (%)", "min",
  lambda c: mean_of(c, [f"W/focal_heldout_zoom/{z}/median_log_err_pct" for z in ("0.45", "1.9")]),
  )
H("focal_real_lens", "camera", "focal error on a real second lens", "min", P("B/focal_real_lens/err_pct"),
  why="BDD has no calibration and Waymo cameras share one lens model (v72 'focal_second_camera'); no labelled real second lens exists.")
for hz in ("0.5s", "1s", "2s"):
    H(f"brake_auc_{hz}", "brake", f"brake ROC-AUC @{hz}", "max", P(f"W/brake/{hz}/auc", "M/brake_auc" if hz == "1s" else "M/__none__"))
H("brake_prauc_1s", "brake", "brake PR-AUC (AP) @1s", "max", P("W/brake/1s/ap"))
H("brake_ece_1s", "brake", "brake ECE @1s (raw)", "min", P("W/brake/1s/ece10"))
H("brake_brier_1s", "brake", "brake Brier @1s (raw)", "min", P("W/brake/1s/brier"))
H("brake_meanp_gap_1s", "brake", "abs(mean P / prevalence - 1) @1s (raw)", "min", lambda c: ratio_gap(c, "W/brake/1s/mean_p", "W/brake/1s/pos_rate"))
H("brake_ece_cal_1s", "brake", "brake ECE @1s (calibrated)", "min", P("W/brake_calibrated/1s/ece10"))
H("brake_brier_cal_1s", "brake", "brake Brier @1s (calibrated)", "min", P("W/brake_calibrated/1s/brier"))
H("brake_meanp_gap_cal_1s", "brake", "abs(mean P / prevalence - 1) @1s (calibrated)", "min", lambda c: ratio_gap(c, "W/brake_calibrated/1s/mean_p", "W/brake_calibrated/1s/pos_rate"))
H("brake_auc_bdd_video", "brake", "brake ROC-AUC @1s BDD video (IMU labels)", "max", P("B/video/brake/1s/auc"))
H("decel_mae", "brake", "decel MAE (m/s2)", "min", P("W/decel_mae_ms2", "M/decel_mae"))
H("kp_pck10", "world heads (dev-subset)", "keypoints PCK@0.1", "max", P("M/kp_pck10"))
H("kp_pck20", "world heads (dev-subset)", "keypoints PCK@0.2", "max", P("M/kp_pck20"))
H("latent_cos_raw", "world heads (dev-subset)", "future latent cosine (raw)", "max", P("W/latent_cosine", "M/latent_cos"))
H("latent_vs_copy", "world heads (dev-subset)", "future latent cosine minus copy baseline", "max", lambda c: diff(c, "M/latent_cos", "M/latent_cos_copy"), tol_abs=0.02)
H("latent_beats_copy", "world heads (dev-subset)", "share of windows beating copy (latent)", "max", P("M/latent_beats_copy"), tol_abs=0.03)
H("fdepth_vs_copy", "world heads (dev-subset)", "future depth AbsRel: copy minus model", "max", lambda c: diff(c, "M/fdepth_absrel_copy", "M/fdepth_absrel"), tol_abs=0.01)
H("occ_vs_copy_1s", "world heads (dev-subset)", "occupancy IoU +1s minus copy baseline", "max", lambda c: diff(c, "M/occ_iou_1s", "M/occ_iou_1s_copy_pred"), tol_abs=0.01)
H("occ_iou_now", "world heads (dev-subset)", "occupancy IoU now", "max", P("M/occ_iou_now"))
for k, lab in (("same", "same view"), ("temporal", "temporal"), ("dyn", "dynamic"), ("xcam", "cross-camera"), ("behind", "behind")):
    H(f"splat_psnr_{k}", "world heads (dev-subset)", f"splat PSNR {lab} (dB)", "max", P(f"M/splat_psnr_{k}"))
H("splat_depth_absrel", "world heads (dev-subset)", "splat depth AbsRel", "min", P("M/splat_depth_absrel"))
HEAD_IDS = [h[0] for h in HEADS]
HEAD = {h[0]: h for h in HEADS}


# ------------------------------------------------------------------ ingestion
def norm_tag(t):
    t = re.sub(r"^(v\d+(?:\.\d+)?)ep(\d+)$", r"\1_ep\2", t)
    return t


def vkey(rec):
    m = re.match(r"v(\d+)(?:[._](\d+))?", rec["tag"])
    major = int(m.group(1)) if m else 99
    minor = int(m.group(2)) if m and m.group(2) and not rec["tag"].startswith(f"v{major}_ep") else 0
    ep = rec.get("epoch")
    if ep is None:
        e = re.search(r"ep(\d+)", rec["tag"])
        ep = int(e.group(1)) if e else 0
    return (major, minor, ep, rec.get("added", 0))


def eval_key(split, W, B):
    n = (W or {}).get("n_windows")
    bs = ((B or {}).get("static") or {}).get("n_windows")
    bv = ((B or {}).get("video") or {}).get("n_windows")
    return f"{split}|waymo{n}w|bdd{bs}s{bv}v"


def v72_adapter(R):
    """v72_train.py results -> (model, W-like dict). Heads covered: brake@1s, focal crops, motion chain."""
    out = {}
    for model, key in (("v7_2", "calibrated"), ("v7_ep18", "raw_v7")):
        W = {}
        b = ((R.get("brake_test") or {}).get("1.0") or (R.get("brake_test") or {}).get("1") or {}).get(key)
        if b:
            W["brake"] = {"1s": {"auc": b.get("roc_auc"), "ap": b.get("pr_auc"), "ece10": b.get("ece"), "brier": b.get("brier"), "mean_p": b.get("mean_p"), "pos_rate": b.get("prevalence")}}
        f = {}
        for crop, x in (R.get("focal_test") or {}).items():
            k = "v7_2_median_abs_log_err_pct" if model == "v7_2" else "v7_median_abs_log_err_pct"
            f[str(crop)] = {"median_log_err_pct": x.get(k), "unseen": not x.get("seen_in_training")}
        if f:
            W["focal_heldout_zoom"] = f
        mc = ((R.get("motion_chain_test") or {}).get(model) or {}).get("summary", {}).get("all")
        if mc:
            W["motion_chain"] = {"vertical_abs_end_median": mc.get("vertical_abs_end_median"), "end_err_pct_path_median": mc.get("end_err_pct_path_median")}
        if W:
            out[model] = W
    return out


def pick_root(doc, split):
    order = {"locked_test": ["waymo_test", "waymo_dev", "waymo"], "dev": ["waymo_dev", "waymo_test", "waymo"]}.get(split, ["waymo", "waymo_dev", "waymo_test"])
    for k in order:
        if k in doc and isinstance(doc[k], dict):
            return k
    return None


def make_rec(tag, split, ekey, ctx, meta, src):
    heads = {}
    for hid, _, _, _, fn, _ in HEADS:
        try:
            v = fn(ctx)
        except Exception:
            v = None
        if v is not None and math.isfinite(v):
            heads[hid] = round(v, 6)
    mm = re.match(r"v\d+(?:[._]\d+)?", tag)
    model = meta.get("model") or (mm.group(0).replace("_", ".") if mm else tag)
    return dict(id=f"{tag}|{split}|{ekey}", tag=tag, model=model, checkpoint=meta.get("checkpoint"), epoch=meta.get("epoch"), split=split, eval_call=ekey,
                source_file=src, n_heads=len(heads), heads=heads, added=int(time.time()))


def ingest(path, tag, split, notes=None):
    src = os.path.relpath(os.path.abspath(path), REPO) if os.path.abspath(path).startswith(REPO) else path
    recs = []
    if path.endswith(".jsonl"):
        for ln in open(path):
            if not ln.strip():
                continue
            d = json.loads(ln)
            sp = split or "dev_subset"
            t = f"{tag}_ep{int(d['epoch']):02d}" if tag else f"ep{int(d['epoch']):02d}"
            recs.append(make_rec(t, sp, "trainquick", Ctx(M=d.get("metrics", {})), dict(epoch=d.get("epoch"), checkpoint=f"step{d.get('step')}", model=tag), src))
        return recs
    doc = json.load(open(path))
    if isinstance(doc.get("runs"), dict):                       # step0.json: several models, one eval call
        for name, sub in doc["runs"].items():
            sp = split or "locked_test"
            rk = pick_root(sub, sp)
            recs.append(make_rec(norm_tag(name), sp, eval_key(sp, sub.get(rk), sub.get("bdd")), Ctx(sub.get(rk), sub.get("bdd")),
                                 dict(checkpoint=sub.get("checkpoint"), epoch=sub.get("epoch")), src))
        return recs
    if "replay_test" in doc:                                      # v73_depth.py results (stepa / probe): depth + vehicle detection of the replay on the locked-test windows
        sp = split or "locked_test"
        rt = doc["replay_test"]
        W = {"depth": rt.get("depth_reported_by_Acc"), "detection_v6": {"by_class": {"vehicle": rt.get("detection_vehicle")}}}
        ekey = "locked_test|waymo3056w|bdd2400s2059v" if rt.get("stride") == 5 and sp == "locked_test" else f"{sp}|v73replay"      # same Waymo windows as the full call (BDD not replayed)
        recs.append(make_rec(norm_tag(tag or str(doc.get("tag"))), sp, ekey, Ctx(W), dict(checkpoint=(doc.get("meta") or {}).get("checkpoint"), epoch=(doc.get("meta") or {}).get("epoch")), src))
        return recs
    if "brake_test" in doc or "focal_test" in doc or "motion_chain_test" in doc:   # v72_train.py results
        sp = split or "locked_test"
        for model, W in v72_adapter(doc).items():
            t = norm_tag(model if not tag or tag == "auto" else (tag if model == "v7_2" else model))
            recs.append(make_rec(t, sp, f"{sp}|v72call", Ctx(W), dict(model=model.replace("_", ".")), src))
        return recs
    rk = None
    if split is None:
        split = "locked_test" if "waymo_test" in doc else "dev" if "waymo_dev" in doc else "val202" if "waymo" in doc else "unknown"
    rk = pick_root(doc, split)
    t = norm_tag(tag or str(doc.get("run") or os.path.basename(path)))
    if rk:
        recs.append(make_rec(t, split, eval_key(split, doc[rk], doc.get("bdd")), Ctx(doc[rk], doc.get("bdd")),
                             dict(checkpoint=doc.get("checkpoint"), epoch=doc.get("epoch")), src))
    else:
        recs.append(make_rec(t, split, f"{split}|unknown-shape", Ctx(doc, doc.get("bdd"), doc), dict(), src))
    return recs


# ------------------------------------------------------------------ analysis
def load():
    if os.path.exists(SB_JSON):
        return json.load(open(SB_JSON))
    return {"records": []}


def add_records(db, recs):
    for r in recs:
        db["records"] = [x for x in db["records"] if x["id"] != r["id"]] + [r]


def gap(hid, cur, best):
    _, _, _, dirn, _, o = HEAD[hid]
    if "tol_abs" in o:                       # margin metrics: absolute points
        return ((best - cur) if dirn == "max" else (cur - best)), "abs"
    den = max(abs(best), o.get("floor", 1e-6))
    return (((best - cur) if dirn == "max" else (cur - best)) / den), "rel"


def bad(hid, g, kind):
    _, _, _, _, _, o = HEAD[hid]
    return g > (o["tol_abs"] if kind == "abs" else TOL)


def groups(db):
    G = {}
    for r in db["records"]:
        G.setdefault((r["split"], r["eval_call"]), []).append(r)
    for k in G:
        G[k].sort(key=vkey)
    return G


def ref_group(G):
    c = [k for k in G if k[0] == REF_SPLIT]
    return max(c, key=lambda k: len(G[k])) if c else None


def analyse(recs):
    """returns per head: best (value,tag), latest, gap of latest vs best, worst historical regression."""
    out = {}
    for hid in HEAD_IDS:
        dirn = HEAD[hid][3]
        series = [(r["tag"], r["heads"][hid]) for r in recs if hid in r["heads"]]
        if not series:
            continue
        best = (max if dirn == "max" else min)(series, key=lambda x: x[1])
        last_rec = recs[-1]
        cur = (last_rec["tag"], last_rec["heads"][hid]) if hid in last_rec["heads"] else None
        g = kind = None
        if cur:
            g, kind = gap(hid, cur[1], best[1])
        hist = []
        run_best = None
        for i, (t, v) in enumerate(series):
            if run_best is not None and t != series[-1][0]:
                gg, kk = gap(hid, v, run_best[1])
                if bad(hid, gg, kk):
                    hist.append((t, v, run_best[0], run_best[1], gg, kk))
            if run_best is None or (v > run_best[1] if dirn == "max" else v < run_best[1]):
                run_best = (t, v)
        out[hid] = dict(best=best, latest=cur, gap=g, kind=kind, off=bool(cur and bad(hid, g, kind)), hist=hist, n=len(series), missing_latest=cur is None)
    return out


def fmt(v):
    if v is None:
        return "-"
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.3f}"
    return f"{v:.4f}"


def fgap(g, kind):
    return f"{g * 100:+.1f}%" if kind == "rel" else f"{g:+.4f} abs"


def table(recs, show_best=True, max_cols=None, title_note=""):
    cols = recs if not max_cols or len(recs) <= max_cols else recs[-max_cols:]
    an = analyse(recs)
    lines = []
    head = "| head | better | " + " | ".join(f"{c['tag']}" for c in cols) + (" | best |" if show_best else " |")
    lines += [head, "|" + "---|" * (2 + len(cols) + (1 if show_best else 0))]
    last_g = None
    for hid in HEAD_IDS:
        if hid not in an:
            continue
        g = HEAD[hid][1]
        if g != last_g:
            lines.append(f"| **{g}** |" + " |" * (1 + len(cols) + (1 if show_best else 0)))
            last_g = g
        bv = an[hid]["best"][1]
        cells = []
        for c in cols:
            v = c["heads"].get(hid)
            cell = fmt(v)
            if v is not None and abs(v - bv) < 1e-12:
                cell = f"**{cell}**"
            cells.append(cell)
        flag = " (!)" if an[hid]["off"] else ""
        lines.append(f"| {HEAD[hid][2]}{flag} | {'up' if HEAD[hid][3] == 'max' else 'down'} | " + " | ".join(cells) + (f" | {an[hid]['best'][1]:.4g} ({an[hid]['best'][0]}) |" if show_best else " |"))
    return "\n".join(lines)


def meta_table(recs):
    L = ["| tag | model | checkpoint | epoch | split | eval call | source file | heads |", "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['tag']} | {r['model']} | {r.get('checkpoint') or '-'} | {r.get('epoch') if r.get('epoch') is not None else '-'} | {r['split']} | {r['eval_call']} | {r['source_file']} | {r['n_heads']} |")
    return "\n".join(L)


def off_rows(an):
    rows = [(hid, a) for hid, a in an.items() if a["off"]]
    rows.sort(key=lambda x: -(x[1]["gap"] if x[1]["kind"] == "rel" else x[1]["gap"] * 10))
    return rows


NOTE = """## How to hook it in

Every training or eval job must call the tracker after each eval, so a regression shows up the same hour, not three versions later:

```
python eval/fcw/hydra/head_tracker.py --add RESULT.json --tag v7.3_ep04 --split locked_test --report
```

* `--add` takes any eval JSON (`gt_eval7.py` output, `step0.json`, `val_epNN.json`, `v72_train.py` `results_*.json`, `*_final.json`) or a run's `metrics.jsonl` (one record per epoch). Files that hold several runs (step0) are split into one record per run and `--tag` is ignored for them.
* `--split` is `locked_test` for the frozen 99-drive test split, `dev` for the 30-drive dev split, `dev_subset` for the quick in-training eval, `val202` for the old v5/v6 final eval on all 202 drives. Records are compared only inside the same split AND the same eval call (windows, stride, drives). Never add a model under `locked_test` unless it came from the same `gt_eval7.py` call as the step0 baselines (stride 5, 3056 windows).
* Tags sort by version: `v5`, `v6`, `v7_ep18`, `v7.1_ep05`, `v7.2`, `v7.3_ep04`. Re-adding the same tag/split/call replaces the record.
* Wire it in: `gt_job_v7.sh` / `v72_train.py` end with `python head_tracker.py --add "$OUT" --tag "$TAG" --split locked_test --report` and print the OFF TRACK section; ship nothing while that section lists a head.
* Raw JSON copies live in `results/scoreboard/raw/`; the machine-readable state is `results/scoreboard/head_scoreboard.json`. Regenerate this file with `--report`.
"""


def report(db):
    G = groups(db)
    rk = ref_group(G)
    L = ["# Per-head scoreboard", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `eval/fcw/hydra/head_tracker.py`. Tolerance: a head is OFF TRACK when the latest version is more than {TOL * 100:.0f}% worse than the best version in the same comparable group.", "", NOTE]
    allv = set()
    for r in db["records"]:
        allv |= set(r["heads"])
    untracked = [h for h in HEAD_IDS if h not in allv]
    ref_vals = set()
    if rk:
        for r in G[rk]:
            ref_vals |= set(r["heads"])
    # ---- OFF TRACK
    L += ["## OFF TRACK", ""]
    if rk:
        recs = G[rk]
        an = analyse(recs)
        latest = recs[-1]["tag"]
        L += [f"Reference group: split `{rk[0]}`, eval call `{rk[1]}`, versions {', '.join(r['tag'] for r in recs)}. Latest version: **{latest}**.", ""]
        rows = off_rows(an)
        L += ["### Heads worse than 3% vs best version (latest vs best)", "", "| head | latest | best | gap |", "|---|---|---|---|"]
        for hid, a in rows:
            L.append(f"| {HEAD[hid][2]} | {fmt(a['latest'][1])} | {fmt(a['best'][1])} ({a['best'][0]}) | **{fgap(a['gap'], a['kind'])} worse** |")
        if not rows:
            L.append("| none | | | |")
        miss = [h for h, a in an.items() if a["missing_latest"]]
        L += ["", f"### Heads measured before but missing in latest version ({latest})", ""]
        L += [f"- {HEAD[h][2]}: best {fmt(an[h]['best'][1])} ({an[h]['best'][0]})" for h in miss] or ["- none"]
        hist = [(hid, x) for hid, a in an.items() for x in a["hist"]]
        L += ["", "### Regressions earlier in the history (a version worse than the best before it by more than 3%)", "", "| head | version | value | best before | gap |", "|---|---|---|---|---|"]
        for hid, (t, v, bt, bv, gg, kk) in sorted(hist, key=lambda x: -x[1][4]):
            L.append(f"| {HEAD[hid][2]} | {t} | {fmt(v)} | {fmt(bv)} ({bt}) | {fgap(gg, kk)} worse |")
        if not hist:
            L.append("| none | | | | |")
    else:
        L += ["No locked_test records yet.", ""]
    L += ["", "### Untracked heads (no metric in any record)", ""]
    L += [f"- {HEAD[h][2]} (`{h}`)" + (f": {HEAD[h][5]['why']}" if HEAD[h][5].get("why") else "") for h in untracked] or ["- none"]
    notlocked = [h for h in HEAD_IDS if h in allv and h not in ref_vals]
    L += ["", "### Heads with no locked-test metric (only on dev / dev-subset / other calls)", ""]
    L += [f"- {HEAD[h][2]} (`{h}`)" for h in notlocked] or ["- none"]
    L += ["", "Known structural gaps from the audit: scene/weather accuracy, accel head, `lane_type`, side-camera depth, traffic-light recall on Waymo (no labels), truck_bus / motorbike recall (only the sub-type accuracy exists), focal on a real second lens.", ""]
    # ---- reference table
    if rk:
        L += [f"## Per-head table, locked test split (`{rk[1]}`)", "", "Columns = versions on the same split and eval call; best value in **bold**; (!) = latest version OFF TRACK. BDD heads come from the same call (BDD val). Cyclist rows rest on 13-375 objects: noisy.", "", table(G[rk]), ""]
    # ---- other groups
    L += ["## Other splits and eval calls (NOT comparable with the locked test table)", ""]
    for k in sorted(G, key=lambda k: (k == rk, k)):
        if k == rk:
            continue
        recs = G[k]
        L += [f"### split `{k[0]}`, eval call `{k[1]}`  - not comparable with the locked test table", ""]
        if len(recs) == 1:
            L += [f"Single record ({recs[0]['tag']}): nothing to compare against yet.", ""]
        L += [table(recs, max_cols=7), ""]
        if len(recs) > 1:
            an = analyse(recs)
            rows = off_rows(an)
            L += ["", f"Within this group, latest ({recs[-1]['tag']}) worse than its best by more than 3%: " + (", ".join(f"{HEAD[h][2]} {fgap(a['gap'], a['kind'])}" for h, a in rows[:20]) if rows else "none") + ("" if len(rows) <= 20 else f" ... (+{len(rows) - 20} more)"), ""]
    L += ["## Records (provenance)", "", meta_table(sorted(db["records"], key=lambda r: (r["split"], r["eval_call"], vkey(r)))), ""]
    os.makedirs(os.path.dirname(SB_MD), exist_ok=True)
    open(SB_MD, "w").write("\n".join(L))
    # json
    summ = {}
    if rk:
        an = analyse(G[rk])
        summ = dict(reference_group=dict(split=rk[0], eval_call=rk[1], versions=[r["tag"] for r in G[rk]]),
                    off_track=[dict(head=h, label=HEAD[h][2], latest=a["latest"], best=a["best"], gap=a["gap"], gap_kind=a["kind"]) for h, a in off_rows(an)])
    summ["untracked_heads"] = untracked
    summ["not_on_locked_test"] = notlocked
    db["catalog"] = {h[0]: dict(group=h[1], label=h[2], better="higher" if h[3] == "max" else "lower") for h in HEADS}
    db["summary"] = summ
    db["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(SB_JSON), exist_ok=True)
    json.dump(db, open(SB_JSON, "w"), indent=1)
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", help="eval JSON / metrics.jsonl to ingest")
    ap.add_argument("--tag", help="version tag, e.g. v7_ep18, v7.3_ep04 (ignored for multi-run files)")
    ap.add_argument("--split", help="locked_test | dev | dev_subset | val202 | ... (auto-detected if omitted)")
    ap.add_argument("--report", action="store_true", help="rewrite docs/head_scoreboard.md and head_scoreboard.json")
    a = ap.parse_args()
    db = load()
    if a.add:
        recs = ingest(a.add, a.tag, a.split)
        add_records(db, recs)
        print(f"added {len(recs)} record(s): " + ", ".join(f"{r['tag']}[{r['split']}, {r['n_heads']} heads]" for r in recs[:6]) + (" ..." if len(recs) > 6 else ""))
        if not a.report:
            os.makedirs(os.path.dirname(SB_JSON), exist_ok=True)
            json.dump(db, open(SB_JSON, "w"), indent=1)
    if a.report or not a.add:
        s = report(db)
        print(f"wrote {os.path.relpath(SB_MD, REPO)} and {os.path.relpath(SB_JSON, REPO)}")
        for o in s.get("off_track", []):
            print(f"OFF TRACK  {o['label']}: latest {fmt(o['latest'][1])} vs best {fmt(o['best'][1])} ({o['best'][0]}) gap {fgap(o['gap'], o['gap_kind'])}")
        print("untracked:", ", ".join(s["untracked_heads"]) or "none")


if __name__ == "__main__":
    main()
