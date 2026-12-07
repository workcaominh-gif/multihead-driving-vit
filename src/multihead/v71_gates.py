"""v7.1 gates (docs/perception_audit_2026-11-25.md section 4) and the early-stop rule.
  python v71_gates.py NEW.json BASE.json [--part waymo_dev|waymo_test]   prints one GATE line per gate; exit 42 = fails badly (early stop)
Gate 1 uses vehicle recall @0.35 and the matched-detection position error as an in-job proxy (the 1.5 m camera-start slot error needs wm_cam_baselines on a v8 cache).
Fails badly (any): depth AbsRel > 1.25x v7; vehicle recall@0.35 < 0.75x v7; path ADE > 1.3x v7; brake AUC@1s < v7 - 0.08; vehicle or pedestrian median size
ratio outside 0.6-1.6; non-finite depth."""
import json, math, sys


def g(d, path):
    for k in path.split("/"):
        d = d.get(k) if isinstance(d, dict) else None
        if d is None:
            return None
    return d


def evaluate(new, base, part):
    N, B = new.get(part, {}), base.get(part, {})
    rows, bad = [], []

    def row(name, v, v0, ok):
        rows.append((name, v, v0, None if ok is None else bool(ok)))
    r, r0 = (g(x, "detection_v6/threshold_sweep/0.35/recall") for x in (N, B))
    vr, vr0 = (g(x, "detection_v6/by_class/vehicle/recall") for x in (N, B))
    row("g1 vehicle recall(0.3) >= v7", vr, vr0, None if None in (vr, vr0) else vr >= vr0)
    row("g1 all recall(0.35) >= v7", r, r0, None if None in (r, r0) else r >= r0)
    pe, pe0 = (g(x, "position_error_matched/all/mean_m") for x in (N, B))
    row("g1 proxy matched position error m, <= 0.77x v7", pe, pe0, None if None in (pe, pe0) else pe <= pe0 * 1.5 / 1.95)
    bn = new.get("bdd", {}).get("video", {})
    for k, lim in (("height_drift_m_median", 3), ("tilt_deg_median", 2)):
        v, v0 = g(bn, "ego_motion/dead_reckon_120s/" + k), g(base, "bdd/video/ego_motion/dead_reckon_120s/" + k)
        row(f"g2 BDD 120s {k} < {lim}", v, v0, None if v is None else v < lim)
    for s, x in (g(N, "focal_heldout_zoom") or {}).items():
        if x["unseen"]:
            row(f"g3 focal unseen zoom {s} log err% < 5 and < const", x["median_log_err_pct"], x["const_1p07_log_err_pct"],
                x["median_log_err_pct"] < 5 and x["median_log_err_pct"] < x["const_1p07_log_err_pct"])
    c = g(N, "brake_calibrated/1s") or {}
    row("g4 brake ECE@1s (calibrated) <= 0.02", c.get("ece10"), g(B, "brake_calibrated/1s/ece10"), None if "ece10" not in c else c["ece10"] <= 0.02)
    if c.get("pos_rate"):
        row("g4 mean P within 15% of base rate", c.get("mean_p"), c["pos_rate"], abs(c["mean_p"] / c["pos_rate"] - 1) <= 0.15)
    au, au0 = (g(x, "brake/1s/auc") for x in (N, B))
    row("g4 brake AUC@1s >= v7", au, au0, None if None in (au, au0) else au >= au0)
    for cl in ("vehicle", "pedestrian"):
        q = g(N, f"dims_by_class/{cl}/median_ratio")
        row(f"g5 {cl} median size ratio within 15%", q, g(B, f"dims_by_class/{cl}/median_ratio"), None if q is None else all(0.85 <= x <= 1.15 for x in q))
        if q is not None and not all(0.6 <= x <= 1.6 for x in q):
            bad.append(f"{cl} size ratio {q}")
    mn, mx = g(N, "dims_range_all_dets35/min_m"), g(N, "dims_range_all_dets35/max_m")
    row("g5 all sizes in 0.3-15 m", [mn, mx], None, None if mn is None else mn >= 0.3 and mx <= 15)
    for name, p, higher in (("depth AbsRel", "depth/absrel", False), ("path ADE m", "path/ade_m", False), ("seg mIoU", "seg/miou", True),
                            ("lane", "lane/by_threshold", True), ("sub-type acc", "subtype/accuracy", True)):
        v, v0 = g(N, p), g(B, p)
        if isinstance(v, (int, float)) and isinstance(v0, (int, float)):
            row(f"g6 {name} within 3% of v7", v, v0, v >= v0 * 0.97 if higher else v <= v0 * 1.03)
    d, d0 = g(N, "depth/absrel"), g(B, "depth/absrel")
    if d is not None and d0 and (not math.isfinite(d) or d > 1.25 * d0):
        bad.append(f"depth AbsRel {d} vs {d0}")
    if vr is not None and vr0 and vr < 0.75 * vr0:
        bad.append(f"vehicle recall {vr} vs {vr0}")
    a, a0 = g(N, "path/ade_m"), g(B, "path/ade_m")
    if a is not None and a0 and a > 1.3 * a0:
        bad.append(f"path ADE {a} vs {a0}")
    if au is not None and au0 and au < au0 - 0.08:
        bad.append(f"brake AUC {au} vs {au0}")
    return rows, bad


if __name__ == "__main__":
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "waymo_test"
    rows, bad = evaluate(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), part)
    for n, v, v0, ok in rows:
        print(f"GATE {'PASS' if ok else ('n/a ' if ok is None else 'FAIL')} | {n} | new {v} | ref {v0}")
    print(f"GATES passed {sum(r[3] is True for r in rows)}/{sum(r[3] is not None for r in rows)}; fails badly: {bad or 'no'}")
    sys.exit(42 if bad else 0)
