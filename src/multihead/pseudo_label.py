"""STAGE 2 pseudo-labels (Vietnam): run our current teachers over raw drive video and write compact per-window labels in the
student's clip clock. Colab-ready, resumable, sharded. docs/hydra_plan.md section 5.

WHAT A WINDOW IS. The student's clip: 16 frames at 8 fps (2 s) ending at t_end; t_end = seg_start + k * stride (default every
1 s). Frame i of a source is video frame round(i * fps / 8) (same rule as fcw_student.decode_rgb / loop/common.frame_chunks).
Per-frame labels refer to the LAST frame of the window (the frame the per-frame heads read); clip-level labels use the 3 s after it
(hindsight, allowed because they are only ever training targets).

TEACHERS (reused, not rewritten):
  detector + tracker  BDD100K YOLO26s through ultralytics ByteTrack at 8 fps, classes 0..9 (road users 0..7 as bev_risk.ROAD, 8 light,
                      9 sign). Tracker state is reset per segment; track ids are only unique inside a segment.
  depth               bev_risk.DepthModel (Depth Anything V2 metric outdoor small, the 640-wide frame the pipeline pins) and
                      bev_risk.box_depth for a box's distance; dense map downsampled to 64 x 64 (metres, float16).
  lane / drivable     TwinLiteNet+ (code vendored from chequanghuy/TwinLiteNetPlus @90f1b86, weights medium.pth or the VN fine-tune),
                      640 x 384 canvas as ios/export_lane_twinlite.py, probabilities downsampled to 64 x 64.
  ego path            openpilot driving_vision v0.11 ONNX through ego_inputs.maps / pack: the two ego lane lines at 33 distances
                      -> corridor polygon in the image (margin 0.3 m outside each line). WEAK LINK: flat road at 1.2 m camera height,
                      focal 0.625 x width (ego_inputs's assumption), unknown intrinsics for web-sourced dashcam video; see hydra_plan.md section 6.
                      The 0.2 s "old frame" input is the frame 2 steps (0.25 s) earlier on the 8 fps grid.
  signs               class 9 boxes come free from the detector; the sign READER (edge/signs) is not run here (status recorded).

LABELS PER WINDOW (shard <out>/shards/<source>__<seg>.npz, arrays indexed by window w; M boxes in total):
  t_end, in_used (window overlaps footage gen0 was trained on), dropped (frame hash within 6 bits of a locked frame)
  lane u8 [W,64,64]  drivable u8 [W,64,64] (argmax class, 255 where the teacher is unsure)  depth f16 [W,64,64] metres
  corridor u8 [W,64,64] (255 inside)  path_conf f16 [W]
  entry_cls i8 [W] (corridor.entry_label: 0 none, 1/2/3 enters in (0,1]/(1,2]/(2,3] s, -1 no usable path)  entry_t f32  entry_track i32
  already_inside u8
  box_win i32 [M],  boxes f32 [M,10] = cls, conf, track_id, x1, y1, x2, y2 (0..1), z metres (nan if none), loom 1/s (nan if short
  track), tl (traffic-light colour 1 red 2 green 3 yellow 0 unclear, -1 not a light; HSV heuristic, a WEAK teacher)
  vz f32 [M] closing rate m/s (negative = approaching) from a centred fit of the track's z over +-0.75 s
  meta (json string): source, segment, teachers + status, versions, smoke flag, seconds spent

EXCLUSIONS. Reads pool.json (loop/inventory_split.py). Takes role == "mine" sources (and "pool_new" with --include-pool-new); refuses
every id in pool["locked"]["ids"] (VN val/test sources, held-out compilations, reserved drives); no Nexar video is in the pool. When
locked_hashes.json sits next to the pool, a window whose last frame is within 6 of 64 dHash bits of a locked frame is flagged dropped.
RESUMABLE: each segment is an independent file written atomically (tmp + rename); existing files are skipped. --shard i/n splits
sources over Colab sessions; --minutes caps a run (exit 2 = run again).

  python pseudo_label.py --pool OUT/pool.json --raw-root data/loop/raw --out OUT/hydra_labels \
      --yolo work/BDD100K-yolo26s.pt --twinlite-code work/TwinLiteNetPlus --twinlite-weights work/medium.pth
  python pseudo_label.py --stub --video webui/data/clip_00665.mp4 --out /tmp/hl     plumbing smoke test, synthetic teachers (smoke=true)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FCW = HERE.parent
for _p in (str(HERE), str(FCW), str(FCW / "loop"), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import corridor as C  # noqa: E402

FPS8, RES, WARM_S, LOOK_S, PRE_S = 8, 64, 4.0, 3.0, 2.0
CAM_H, MARGIN_M = 1.2, 0.3
F_CLS, F_CONF, F_ID, F_X1, F_Y1, F_X2, F_Y2, F_Z, F_LOOM, F_TL = range(10)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- teachers


class RealTeachers:
    """Loads what it can; failures are recorded in self.status and the matching label is simply absent (never invented)."""

    def __init__(self, a):
        import torch
        self.torch, self.dev, self.status, self.a = torch, a.device or ("cuda" if torch.cuda.is_available() else "cpu"), {}, a
        import bev_risk as BR
        self.BR = BR
        self.yolo_path, self.yolo = a.yolo or BR.YOLO_PATH, None
        self.depth_m = self.twin = self.op = None
        try:
            self._load_yolo()
            self.status["yolo"] = f"loaded {Path(self.yolo_path).name}"
        except Exception as e:  # noqa: BLE001
            self.status["yolo"] = f"FAILED {type(e).__name__}: {str(e)[:120]}"
        try:
            self.depth_m = BR.DepthModel(self.dev)
            self.status["depth"] = f"loaded {BR.DAV2_NAME}"
        except Exception as e:  # noqa: BLE001
            self.status["depth"] = f"FAILED {type(e).__name__}: {str(e)[:120]}"
        try:
            self._load_twin(a)
        except Exception as e:  # noqa: BLE001
            self.status["twinlite"] = f"FAILED {type(e).__name__}: {str(e)[:120]}"
        try:
            self._load_op(a)
        except Exception as e:  # noqa: BLE001
            self.status["openpilot"] = f"FAILED {type(e).__name__}: {str(e)[:120]}"
        self.status["signs_reader"] = "not run (class 9 boxes only)"

    def _load_yolo(self):
        from ultralytics import YOLO
        self.yolo = YOLO(self.yolo_path)

    def reset_tracker(self):
        try:
            self.yolo.predictor.trackers[0].reset()
        except Exception:  # noqa: BLE001
            self._load_yolo()

    def _load_twin(self, a):
        import torch
        sys.path.insert(0, a.twinlite_code)
        from model.model import TwinLiteNetPlus

        class Cfg:
            config = "medium"
        net = TwinLiteNetPlus(Cfg())
        st = torch.load(a.twinlite_weights, map_location="cpu")
        net.load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=True)
        self.twin = net.to(self.dev).eval()
        self.status["twinlite"] = f"loaded {Path(a.twinlite_weights).name}"

    def _load_op(self, a):
        import base64
        import pickle
        import onnx
        import onnxruntime as ort
        import ego_inputs as EI
        self.EI = EI
        p = Path(a.openpilot_onnx)
        if not p.exists():
            import urllib.request
            urllib.request.urlretrieve(EI.OP_URL, p)
        meta = {m.key: m.value for m in onnx.load(str(p)).metadata_props}
        self.sl = pickle.loads(base64.b64decode(meta["output_slices"]))
        self.op = ort.InferenceSession(str(p), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.maps = None
        self.status["openpilot"] = f"loaded {p.name} on {self.op.get_providers()[0]}"

    # --- per frame
    def track(self, small):
        H, W = small.shape[:2]
        r = self.yolo.track(small, persist=True, tracker="bytetrack.yaml", device=self.dev, conf=0.25, classes=list(range(10)), verbose=False)[0]
        out = []
        if r.boxes is not None and r.boxes.id is not None:
            for b, c, s, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()):
                out.append(dict(id=int(k), cls=int(c), conf=float(s), px=[float(v) for v in b], box=[b[0] / W, b[1] / H, b[2] / W, b[3] / H]))
        return out

    def depth(self, small):
        return self.depth_m(small) if self.depth_m is not None else None

    def lane(self, small):
        if self.twin is None:
            return None, None
        torch = self.torch
        canvas = np.full((384, 640, 3), 114, np.uint8)
        canvas[12:372] = cv2.resize(small, (640, 360), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255).to(self.dev)
        with torch.no_grad():
            drv, lane = self.twin(x)
        lane = torch.softmax(lane, 1)[0, 1].cpu().numpy()[12:372]
        drv = torch.softmax(drv, 1)[0].cpu().numpy()[:, 12:372]            # 2 classes: background, drivable (BDD "direct+alt")
        return cv2.resize(lane, (RES, RES), interpolation=cv2.INTER_AREA), cv2.resize(drv[1], (RES, RES), interpolation=cv2.INTER_AREA)

    def path(self, frame, prev):
        """-> (polygon N x 2 in 0..1 or None, confidence)."""
        if self.op is None:
            return None, 0.0
        EI = self.EI
        H, W = frame.shape[:2]
        if self.maps is None or self.maps[0] != (W, H):
            f = 0.625 * W
            self.maps = ((W, H), EI.maps(W, H, 910, 256, 47.6, f), EI.maps(W, H, 455, 256, 151.8, f), f)
        _, N, Wd, f = self.maps
        img = np.concatenate([EI.pack(prev, N), EI.pack(frame, N)])[None]
        big = np.concatenate([EI.pack(prev, Wd), EI.pack(frame, Wd)])[None]
        o = self.op.run(None, {"img": img, "big_img": big})[0][0].astype(np.float32)
        return lane_polygon(o, self.sl, W, H, f)


def lane_polygon(o, sl, W, H, focal, conf_min=0.3):
    """openpilot raw output -> ego corridor polygon (0..1). Only the two ego lane lines are used (indices 1, 2)."""
    import ego_inputs as EI
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    raw = o[sl["lane_lines"]]
    lanes = raw[: raw.size // 2].reshape(4, 33, 2)
    p = sig(o[sl["lane_lines_prob"]])[1::2]
    conf = float(min(p[1], p[2]))
    if conf < conf_min:
        return None, conf
    x = EI.X_IDXS
    keep = (x >= 4.0) & (x <= 80.0)
    yl, yr = lanes[1, keep, 0], lanes[2, keep, 0]
    xs = x[keep]
    fm, cxm, cym = 910.0, 256.0, 47.6

    def px(xx, yy):
        u = cxm + fm * yy / xx
        v = cym + fm * CAM_H / xx
        return (W / 2 + f_ * (u - cxm) / fm) / W, (H / 2 + f_ * (v - cym) / fm) / H     # virtual narrow camera -> source frame (horizon at mid-height)

    f_ = focal
    sign = 1.0
    if px(xs[0], yl[0])[0] > px(xs[0], yr[0])[0]:   # the model's lateral axis sign is not assumed: left line must project left of right
        sign = -1.0
    # margin: push each line outward by MARGIN_M (away from the other line)
    left = [px(a, sign * (b + (-MARGIN_M if b < yr[i] else MARGIN_M))) for i, (a, b) in enumerate(zip(xs, yl))]
    right = [px(a, sign * (b + (MARGIN_M if b > yl[i] else -MARGIN_M))) for i, (a, b) in enumerate(zip(xs, yr))]
    poly = np.array(left + right[::-1], np.float32)
    return np.clip(poly, 0.0, 1.0), conf


def light_colour(small, px):
    """HSV heuristic for a traffic-light crop: brightest saturated blob decides red / green / yellow. Weak teacher (no reader
    model in the repo for colours); spot-checked by teacher_qc_sheets.py like every other label."""
    x1, y1, x2, y2 = [int(round(v)) for v in px]
    crop = small[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
    if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 3:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > 90) & (hsv[..., 2] > 150)
    if m.sum() < 3:
        return 0
    h = hsv[..., 0][m].astype(int)
    red, yel, grn = ((h < 8) | (h > 170)).sum(), ((h >= 15) & (h <= 35)).sum(), ((h >= 45) & (h <= 95)).sum()
    best = max(red, yel, grn)
    return 0 if best < 3 else (1 if best == red else 3 if best == yel else 2)


class StubTeachers:
    """Synthetic teachers for the plumbing test: a car crossing the corridor, a gradient depth, a fixed trapezoid path."""
    status = {k: "STUB (synthetic, smoke test only)" for k in ("yolo", "depth", "twinlite", "openpilot")}

    def __init__(self, a):
        self.n = 0

    def reset_tracker(self):
        self.n = 0

    def track(self, small):
        self.n += 1
        t = self.n / 8.0
        x = min(0.95, 0.05 + 0.1 * t)
        return [dict(id=1, cls=2, conf=0.9, px=[0, 0, 0, 0], box=[x - 0.06, 0.45, x + 0.06, 0.62]),
                dict(id=2, cls=2, conf=0.8, box=[0.40, 0.5 - 0.01 * t, 0.46, 0.58], px=[0, 0, 0, 0])]

    def depth(self, small):
        H, W = small.shape[:2]
        return np.tile(np.linspace(60, 3, H, dtype=np.float32)[:, None], (1, W))

    def lane(self, small):
        r = np.random.default_rng(self.n)
        return r.random((RES, RES)).astype(np.float32) * 0.2, np.tile(np.linspace(0, 1, RES, dtype=np.float32)[:, None], (1, RES))

    def path(self, frame, prev):
        return np.array([[0.40, 0.95], [0.47, 0.5], [0.53, 0.5], [0.60, 0.95]], np.float32), 0.9


# ----------------------------------------------------------------------------- video + segment


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n, n / fps


def iter_frames8(path, i0, i1):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    at = int(round(i0 * fps / FPS8))
    if at:
        cap.set(cv2.CAP_PROP_POS_FRAMES, at)
    for i in range(i0, i1):
        want = int(round(i * fps / FPS8))
        while at < want:
            if not cap.grab():
                cap.release()
                return
            at += 1
        ok, f = cap.read()
        at += 1
        if not ok:
            break
        yield i, f
    cap.release()


def fit_slope(ts, vs):
    if len(vs) < 4 or ts[-1] - ts[0] < 0.5:
        return float("nan")
    return float(np.polyfit(ts, vs, 1)[0])


def run_segment(T, path, seg_idx, seg_start, seg_end, duration, args, locked_hashes=None, used_ranges=()):
    from common import hash_int, near_any
    import bev_risk as BR
    stride = max(1, int(round(args.stride_s * FPS8)))
    first_end = int(round(max(seg_start, PRE_S) * FPS8))
    ends = list(range(first_end - first_end % stride + (stride if first_end % stride else 0), int(round(seg_end * FPS8)), stride))
    ends = [e for e in ends if e / FPS8 >= PRE_S and e / FPS8 <= duration - 0.2]
    if not ends:
        return None
    i0 = max(0, int((seg_start - WARM_S) * FPS8))
    i1 = min(int(duration * FPS8) - 1, ends[-1] + int(LOOK_S * FPS8) + 1)
    T.reset_tracker()
    rec, win_end = {}, set(ends)
    lanes, drvs, depths, hashes = {}, {}, {}, {}
    prev_frames = []
    for i, frame in iter_frames8(path, i0, i1):
        h, w = frame.shape[:2]
        small = frame if w <= 640 else cv2.resize(frame, (640, int(round(h * 640 / w))), interpolation=cv2.INTER_AREA)
        dets = T.track(small)
        dm = T.depth(small)
        sh, sw = small.shape[:2]
        for d in dets:
            d["px"] = [d["box"][0] * sw, d["box"][1] * sh, d["box"][2] * sw, d["box"][3] * sh]
            z = BR.box_depth(dm, d["px"]) if dm is not None else None
            d["z"] = float(z) if z is not None else float("nan")
            d["tl"] = light_colour(small, d["px"]) if d["cls"] == 8 else -1
        prev = prev_frames[-2] if len(prev_frames) >= 2 else frame
        poly, conf = T.path(frame, prev)
        prev_frames = (prev_frames + [frame])[-2:]
        rec[i] = dict(dets=dets, poly=poly, conf=conf)
        if i in win_end:
            ln, dr = T.lane(small)
            lanes[i], drvs[i] = ln, dr
            depths[i] = None if dm is None else cv2.resize(dm, (RES, RES), interpolation=cv2.INTER_AREA)
            hashes[i] = hash_int(small)
    W = []
    for e in ends:
        if e not in rec:
            continue
        # track histories for velocity / looming (centred +-0.75 s)
        hist = {}
        for j in range(e - 6, e + 7):
            for d in rec.get(j, {}).get("dets", []):
                if d["cls"] < 8:
                    hist.setdefault(d["id"], []).append((j / FPS8, d["box"][3] - d["box"][1], d.get("z", float("nan"))))
        rows = []
        for d in rec[e]["dets"]:
            hs = hist.get(d["id"], [])
            ts = [t for t, _, _ in hs]
            zs = [(t, z) for t, _, z in hs if z == z]
            vz = fit_slope([t for t, _ in zs], [z for _, z in zs])
            lm = C.loom([hh for _, hh, _ in hs], ts) if d["cls"] < 8 else float("nan")
            b = d["box"]
            rows.append([d["cls"], d["conf"], d["id"], b[0], b[1], b[2], b[3], d.get("z", float("nan")), lm, d.get("tl", -1), vz])
        frames = [{d["id"]: d["box"] for d in rec[j]["dets"] if d["cls"] < 8} if j in rec else {} for j in range(e, min(e + int(LOOK_S * FPS8), max(rec)) + 1)]
        polys = [rec[j]["poly"] if j in rec else None for j in range(e, e + len(frames))]
        res = C.entry_label(frames, polys, fps=FPS8) if len(frames) > 1 else dict(cls=-1, t=None, track=None, already_inside=False)
        t_end = e / FPS8
        dropped = bool(locked_hashes is not None and near_any(hashes[e], locked_hashes))
        W.append(dict(t=t_end, used=any(a < t_end and t_end - PRE_S < b for a, b in used_ranges), dropped=dropped, res=res, rows=rows,
                      lane=lanes[e], drv=drvs[e], depth=depths[e], poly=rec[e]["poly"], conf=rec[e]["conf"]))
    if not W:
        return None
    n = len(W)
    z64 = lambda: np.zeros((n, RES, RES))  # noqa: E731
    lane, drv, dep, cor = z64(), np.full((n, RES, RES), 255.0), z64(), z64()
    for k, w in enumerate(W):
        if w["lane"] is not None:
            lane[k] = w["lane"]
            d = w["drv"]
            drv[k][d > 0.65] = 0                       # drivable (BDD direct + alternative merged by TwinLite)
            drv[k][d < 0.35] = 2                       # background
            drv[k][(d >= 0.35) & (d <= 0.65)] = 255    # teacher unsure: ignored by the loss
        if w["depth"] is not None:
            dep[k] = w["depth"]
        cor[k] = C.rasterise(w["poly"], RES)
    box_win = np.array([k for k, w in enumerate(W) for _ in w["rows"]], np.int32)
    allrows = np.array([r for w in W for r in w["rows"]], np.float32).reshape(-1, 11)
    return dict(
        t_end=np.array([w["t"] for w in W], np.float32), in_used=np.array([w["used"] for w in W], np.uint8),
        dropped=np.array([w["dropped"] for w in W], np.uint8), lane=(lane * 255).astype(np.uint8), drivable=drv.astype(np.uint8),
        depth=dep.astype(np.float16), corridor=cor.astype(np.uint8), path_conf=np.array([w["conf"] for w in W], np.float16),
        entry_cls=np.array([w["res"]["cls"] for w in W], np.int8), entry_t=np.array([w["res"]["t"] if w["res"]["t"] is not None else np.nan for w in W], np.float32),
        entry_track=np.array([w["res"]["track"] if w["res"]["track"] is not None else -1 for w in W], np.int32),
        already_inside=np.array([w["res"]["already_inside"] for w in W], np.uint8), box_win=box_win, boxes=allrows[:, :10], vz=allrows[:, 10])


def save_shard(path, arrs, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrs)
    os.replace(tmp, path)


def segment_stats(arrs):
    n = len(arrs["t_end"])
    if n == 0:
        return dict(windows=0)
    M = len(arrs["box_win"])
    win_box = np.zeros(n, bool)
    win_box[np.unique(arrs["box_win"])] = True if M else False
    rows = arrs["boxes"]
    return dict(windows=n, boxes_per_win=round(M / n, 2), win_with_box=round(float(win_box.mean()), 3),
                path_ok=round(float((arrs["entry_cls"] >= 0).mean()), 3), entry_pos=round(float((arrs["entry_cls"] > 0).mean()), 3),
                lane_nonzero=round(float((arrs["lane"].reshape(n, -1).max(1) > 25).mean()), 3),
                drv_valid=round(float((arrs["drivable"] != 255).mean()), 3), depth_valid=round(float((arrs["depth"].astype(np.float32) > 0.1).mean()), 3),
                loom_valid=round(float(np.isfinite(rows[:, 8]).mean()), 3) if M else 0.0, vz_valid=round(float(np.isfinite(arrs["vz"]).mean()), 3) if M else 0.0,
                dropped=round(float(arrs["dropped"].mean()), 3), in_used=round(float(arrs["in_used"].mean()), 3),
                finite=bool(np.isfinite(arrs["depth"].astype(np.float32)).all() and np.isfinite(arrs["path_conf"].astype(np.float32)).all()
                            and np.isfinite(rows[:, :7]).all()))


def failures(st, smoke=False):
    f = []
    if st["windows"] == 0:
        return ["no windows"]
    if not st["finite"]:
        f.append("NaN/inf in depth, path confidence or boxes")
    if smoke:
        return f
    for k, lo in (("win_with_box", 0.2), ("path_ok", 0.15), ("lane_nonzero", 0.2), ("depth_valid", 0.9), ("drv_valid", 0.3)):
        if st[k] < lo:
            f.append(f"{k} {st[k]} < {lo}")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--video", default="", help="single local file (smoke tests only; needs --stub or --local-ok)")
    ap.add_argument("--local-ok", action="store_true")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--include-pool-new", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--seg-s", type=float, default=120.0)
    ap.add_argument("--stride-s", type=float, default=1.0)
    ap.add_argument("--allow-no-hashes", action="store_true", help="run without locked_hashes.json (default: refuse unless --stub)")
    ap.add_argument("--allow-missing", action="store_true", help="continue without a teacher that failed to load (default: stop)")
    ap.add_argument("--max-segments", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--yolo", default="")
    ap.add_argument("--twinlite-code", default="work/TwinLiteNetPlus")
    ap.add_argument("--twinlite-weights", default="work/medium.pth")
    ap.add_argument("--openpilot-onnx", default="work/driving_vision.onnx")
    a = ap.parse_args()
    out = Path(a.out)
    locked, used, hashes, items = set(), {}, None, []
    if a.video:
        if not (a.stub or a.local_ok):
            sys.exit("--video bypasses pool.json exclusions: only with --stub or --local-ok")
        items = [dict(source_id="local_" + Path(a.video).stem, t7_path=a.video, role="local")]
    else:
        from common import load
        pool = load(a.pool)
        locked = set(pool["locked"]["ids"]) | {e["source_id"] for e in pool.get("reserved_drives", [])}
        lh = Path(a.pool).with_name("locked_hashes.json")
        hashes = np.array(load(lh)["hashes"], dtype=np.uint64) if lh.exists() else None
        if hashes is None and not (a.allow_no_hashes or a.stub):
            sys.exit(f"FAIL FAST: {lh} not found (inventory_split.py writes it with the T7 mounted); copy it next to pool.json or pass --allow-no-hashes")
        say("locked ids", len(locked), "locked frame hashes", None if hashes is None else len(hashes))
        items = [e for e in pool["pool"] if e.get("role") == "mine"] + (pool.get("pool_new", []) if a.include_pool_new else [])
        items = [e for e in items if e["source_id"] not in locked]
        assert not any(e["source_id"] in locked for e in items)
    if a.only:
        items = [e for e in items if e["source_id"] in a.only.split(",")]
    i, n = (int(x) for x in a.shard.split("/"))
    items = [e for k, e in enumerate(sorted(items, key=lambda e: e["source_id"])) if k % n == i]
    T = StubTeachers(a) if a.stub else RealTeachers(a)
    say("teachers:", T.status)
    bad = {k: v for k, v in T.status.items() if k in ("yolo", "depth", "twinlite", "openpilot") and not str(v).startswith(("loaded", "STUB"))}
    if bad and not a.allow_missing:
        sys.exit(f"FAIL FAST: teacher(s) not loaded: {bad}")
    ran, consec_bad = 0, 0
    deadline, done, t_run = time.time() + a.minutes * 60, 0, time.time()
    for e in items:
        cands = ([Path(a.raw_root) / f"{e['source_id']}.mp4"] if a.raw_root else []) + [Path(p) for p in (e.get("t7_path"), e.get("drive_path")) if p]
        path = next((p for p in cands if p.exists()), None)
        if path is None:
            say(e["source_id"], "video not found, skipped")
            continue
        fps, nfr, dur = video_info(path)
        nseg = int(math.ceil(dur / a.seg_s))
        vstats = []
        for s in range(nseg):
            dst = out / "shards" / f"{e['source_id']}__{s:04d}.npz"
            if dst.exists():
                continue
            if time.time() > deadline or (a.max_segments and done >= a.max_segments):
                say("cap reached: run again to resume")
                sys.exit(2)
            t0 = time.time()
            arrs = run_segment(T, path, s, s * a.seg_s, min(dur, (s + 1) * a.seg_s), dur, a, hashes, [tuple(r) for r in e.get("used_ranges", [])])
            meta = dict(source=e["source_id"], segment=s, seg_s=a.seg_s, stride_s=a.stride_s, teachers=dict(T.status), smoke=bool(a.stub),
                        seconds=round(time.time() - t0, 1), version=1, frame_clock="8 fps, i/8 s", label_res=RES,
                        windows=0 if arrs is None else int(len(arrs["t_end"])))
            if arrs is None:
                arrs = dict(t_end=np.zeros(0, np.float32))
            st = segment_stats(arrs) if len(arrs["t_end"]) else dict(windows=0)
            fl = failures(st, a.stub) if len(arrs["t_end"]) else []
            meta.update(stats=st, failures=fl)
            ran += 1
            vstats.append(st)
            if fl:
                consec_bad += 1
                say("CHECK FAILED", dst.name, fl)
                if ran <= 3 or consec_bad >= 5:
                    (out).mkdir(parents=True, exist_ok=True)
                    (out / "FAILED.json").write_text(json.dumps(dict(shard=dst.name, failures=fl, stats=st, status=T.status), indent=1))
                    sys.exit(f"FAIL FAST after {ran} segments: {fl}")
            else:
                consec_bad = 0
            save_shard(dst, arrs, meta)
            with open(out / "manifest.jsonl", "a") as fh:
                fh.write(json.dumps(meta) + "\n")
            done += 1
            say(f"{dst.name}: {meta['windows']} windows in {meta['seconds']}s  {st}")
        if vstats:
            ok = [v for v in vstats if v.get("windows")]
            summ = dict(source=e["source_id"], duration_s=round(dur, 1), segments=len(vstats), windows=sum(v["windows"] for v in ok),
                        **{k: round(float(np.mean([v[k] for v in ok])), 3) for k in ("win_with_box", "path_ok", "entry_pos", "lane_nonzero", "depth_valid", "loom_valid") if ok})
            with open(out / "video_summary.jsonl", "a") as fh:
                fh.write(json.dumps(summ) + "\n")
            say("VIDEO SUMMARY", summ)
    say(f"PSEUDO-LABEL DONE: {done} segments, {time.time() - t_run:.0f}s; teachers {T.status}")


if __name__ == "__main__":
    main()
