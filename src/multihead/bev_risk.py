"""BEV collision risk (prototype, 23/11/2026): a physics risk from a metric bird's-eye view of every road user ahead,
next to the learned ViT student (student_kd). Question: does "where is everyone, how fast, will they cross our path"
separate real collisions from normal driving, and does it add anything to the ViT?

Box-growth TTC (prototypes/fcw/ttc.py, the zoo's "ttc" row) scored official mAP 0.61; it only sees one lead box and
how fast it grows. This file instead puts every tracked road user on the ground in metres and ports the app's
trajectory threat rule (ios/DistanceCamera/TrajectoryThreat.swift) to Python.

Per frame (every `stride`-th video frame, 15 fps on the 30 fps Nexar clips):
  1. Detect + track: BDD100K YOLO26s (the phone's model) with ultralytics ByteTrack; road users only
     (person, rider, car, truck, bus, train, motor, bike).
  2. Distance ahead z (m) for each box, from one of three sources:
       ground  the ground plane, as BEVProjection.ground() in BEVWorld.swift: the bottom middle of the box (where the
               wheels touch the road) intersected with a flat road, camera height 1.4 m. The horizon row is fitted
               from the vehicles themselves (BEVVehicleHorizon, Hoiem et al. 2006): on flat ground
               wheels row = horizon row + camera height x box height / real height (car 1.5 m, motor 1.0 m), so with
               the height fixed at 1.4 m each unoccluded car gives one horizon estimate; median over the last 8 s,
               outliers dropped twice, needs 12 samples, kept inside 0.25..0.75 of the picture; no ground distance
               until then (as the app: only while the horizon is sure), or a fixed horizon row when given
               (bev_series(fixed_horizon=...)). Causal (past frames only). No box under 97% of the picture height (cut by the frame).
       dav2    Depth Anything V2 metric outdoor small (HF depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf):
               the median metric depth of the lower-middle part of the box (rows 50..90% of the box, middle 50% of
               its width), so road and background around the object do not leak in.
       fused   inverse-variance mix of the two, with the app's ground-plane error model
               (sigma = z^2/h * 0.025 + 0.08 z + 0.1 m, pitch from the vehicle horizon) and sigma = 0.12 z + 0.3 m
               for dav2; dav2 alone when the ground plane gives nothing.
  3. Lateral x = (u - cx) / f * z (u = box centre column). ASSUMPTION: a 70 degree horizontal field of view for the
     Nexar clips as we have them (640 x 360, already cropped / scaled by Nexar), f = (W/2) / tan(35 deg) = 457 px at
     640 px wide, pinhole, no distortion correction, principal point at the centre (--hfov to change it). Why 70: a
     first try at 110 deg (a typical wide dashcam) put cars across an intersection (clip 01574) at 10 m; Depth
     Anything's metric depth x box height / 1.5 m implies f of about 680 px (HFOV ~50 deg) on daytime clips but
     ~300 px at night, so it does not settle it either; 70 is in between and looks right on the frames we checked.
     Note: for the ground source, TTC and the lateral miss do not depend on f at all (z and x both scale with f;
     x = (u - cx) h / (v - v_horizon)); f only scales the distances shown. For dav2, z is independent of f and x ~ 1/f.
  4. Trajectory threat, ported from TrajectoryThreat.swift with ThreatConfig's defaults, fed (like the
     app) with Kalman-filtered positions (constant velocity, see Kalman2D), not raw detections: per track a robust straight
     line fit of x(t) and z(t) over the last 1.2 s (least squares, refit without the worst sample when it is more than
     3x the RMS residual), at least 5 samples and 0.5 s of history; closing when vz <= -0.5 m/s; TTC = z / -vz;
     lateral miss = how close its near side (centre -/+ class half width) comes to our centre line before we reach it;
     collision course = closing, TTC <= 4 s, miss <= 1.0 m ego half width + 0.3 m margin, confidence >= 0.5
     (confidence = window fill / (1 + rms_z/0.5 + rms_x/0.3)); raised after 3 frames in a row, cleared after 3 without.
     Levels on a raised course: TTC <= 2.0 s WARNING, <= 1.2 s DANGER (the app's traj thresholds).
  5. Continuous risk in [0, 1] (for curves and AP; the app has none): per object
        risk = sigmoid((2.0 - TTC) / 0.4) * path * conf
     with path = 1 when miss <= 1.3 m else exp(-(miss - 1.3) / 0.7), conf = min(1, confidence / 0.5), 0 when not
     closing; the frame's risk is the maximum over objects. So risk 0.5 = TTC 2.0 s on our path (= the app's warning
     TTC) and 0.88 = TTC 1.2 s (= danger). Warn / danger flags come only from the app rule (raised course + level).
     A "gate" flag per frame (for fusion with the ViT): any raised collision course, or any closing object with
     TTC < 2.5 s.

Commands:
  python bev_risk.py run     --clips webui/data --out eval/results/fcw/bev/json [--ids 00665 ...]   (all 3 depth sources)
  python bev_risk.py compare --clips webui/data --json eval/results/fcw/bev/json --out eval/results/fcw/bev/compare.json
  python bev_risk.py render  --clips webui/data --json eval/results/fcw/bev/json --ids 00665 01969 --source dav2
  python bev_risk.py nexar / score   per-clip series and official mAP (fcw_student.official) on the Nexar official
                                     test; written but never run, the full-test step is not planned for now
"""

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
YOLO_PATH = "BDD100K-yolo26s.pt"
DAV2_NAME = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
SOURCES = ("ground", "dav2", "fused")

HFOV_DEG = 70.0  # assumed horizontal field of view of the Nexar clips (see the docstring)
CAM_HEIGHT = 1.4  # m, as BEVWorld
ROAD = {0: "person", 1: "rider", 2: "car", 3: "truck", 4: "bus", 5: "train", 6: "motor", 7: "bike"}
HALF_WIDTH = {"person": 0.3, "rider": 0.4, "car": 0.9, "truck": 1.25, "bus": 1.3, "train": 1.5, "motor": 0.4, "bike": 0.4}
LENGTH = {"person": 0.5, "rider": 1.8, "car": 4.5, "truck": 8.0, "bus": 11.0, "train": 15.0, "motor": 1.8, "bike": 1.8}


class ThreatConfig:  # TrajectoryThreat.swift defaults
    window, min_span, min_samples = 1.2, 0.5, 5
    ego_half_width, margin, horizon = 1.0, 0.3, 4.0
    warning_ttc, danger_ttc = 2.0, 1.2
    min_closing, min_lateral = 0.5, 0.2
    max_speed, max_lateral_speed = 60.0, 8.0
    raise_frames = clear_frames = 3
    min_confidence = 0.5
    gate_ttc = 2.5  # fusion gate (not in the app)


def focal_for(width):
    return (width / 2) / math.tan(math.radians(HFOV_DEG / 2))


# ----------------------------------------------------------------------------- geometry


def ground_z(u, v, W, H, f, horizon, h=CAM_HEIGHT):
    """BEVProjection.ground(): image point (px) -> distance ahead (m) on a flat road, or None."""
    pitch = math.atan((H / 2 - horizon * H) / f)
    ry = (v - H / 2) / f
    den = math.sin(pitch) + ry * math.cos(pitch)
    if den <= 0.015:
        return None
    depth = h / den
    z = depth * (math.cos(pitch) - ry * math.sin(pitch))
    return z if 0.5 <= z <= 80 else None


def wheels_hidden(b, boxes):
    """Another box covers this one's bottom edge and stands lower (nearer): its wheels row is not visible."""
    x1, y1, x2, y2 = b
    for o in boxes:
        if o is b:
            continue
        ox1, oy1, ox2, oy2 = o
        overlap = min(x2, ox2) - max(x1, ox1)
        if overlap > 0.3 * (x2 - x1) and oy2 > y2 + 3 and oy1 < y2:
            return True
    return False


class VehicleHorizon:
    """BEVVehicleHorizon with the camera height fixed: horizon row = wheels row - h * box height / real height."""

    def __init__(self, W, H, fallback=0.5, fixed=None):
        self.W, self.H, self.fallback, self.fixed = W, H, fallback, fixed
        self.samples = deque()
        self.value = fallback if fixed is None else fixed
        self.sure = fixed is not None

    def add(self, t, dets):
        if self.fixed is not None:
            return self.value
        boxes = [d["box"] for d in dets]
        for d in dets:
            if d["cls"] not in ("car", "motor") or d["conf"] < 0.5:
                continue
            x1, y1, x2, y2 = d["box"]
            if y1 <= 0.01 * self.H or y2 >= 0.97 * self.H or x1 <= 0.015 * self.W or x2 >= 0.985 * self.W:
                continue
            if y2 - y1 <= 12 * self.H / 720 or wheels_hidden(d["box"], boxes):
                continue
            real = 1.5 if d["cls"] == "car" else 1.0
            self.samples.append((t, y2 - CAM_HEIGHT * (y2 - y1) / real))
        while self.samples and t - self.samples[0][0] > 8:
            self.samples.popleft()
        if len(self.samples) >= 12:
            a = np.array([s[1] for s in self.samples])
            for _ in range(2):
                m = np.median(a)
                lim = max(3 * 1.48 * np.median(np.abs(a - m)), 0.005 * self.H)
                keep = a[np.abs(a - m) <= lim]
                if len(keep) < 10:
                    return self.value
                a = keep
            hz = float(np.median(a)) / self.H
            if 0.25 <= hz <= 0.75 and np.median(np.abs(a - np.median(a))) < 0.02 * self.H:
                self.value = hz if not self.sure else self.value + (hz - self.value) * 0.3
                self.sure = True
        return self.value


def ground_sigma(z, f):
    return z * z / CAM_HEIGHT * math.sqrt(0.025**2 + (2 / f) ** 2) + 0.08 * z + 0.1


def fuse(zg, zd, f):
    if zg is None:
        return zd
    if zd is None:
        return zg
    sg, sd = ground_sigma(zg, f), 0.12 * zd + 0.3
    wg, wd = 1 / sg**2, 1 / sd**2
    return (wg * zg + wd * zd) / (wg + wd)


# ----------------------------------------------------------------------------- trajectory threat (port)


def robust_fit(t, v):
    """Least squares v = a + b t; refit without the worst sample when it is > 3x the RMS residual."""
    t, v = np.asarray(t), np.asarray(v)

    def ls(idx):
        if len(idx) < 3:
            return None
        tt, vv = t[idx], v[idx]
        mt, mv = tt.mean(), vv.mean()
        sxx = ((tt - mt) ** 2).sum()
        if sxx <= 1e-9:
            return None
        b = ((tt - mt) * (vv - mv)).sum() / sxx
        a = mv - b * mt
        return a, b, math.sqrt(((vv - (a + b * tt)) ** 2).mean())

    idx = np.arange(len(t))
    r = ls(idx)
    if r is None:
        return None
    res = np.abs(v - (r[0] + r[1] * t))
    w = int(res.argmax())
    if res[w] > 3 * max(r[2], 0.05) and len(idx) > 4:
        r2 = ls(idx[idx != w])
        if r2 is not None:
            r = r2
    return r[1], r[0] + r[1] * t[-1], r[2]  # slope, value now, rms


def object_risk(ttc, miss, confidence, c=ThreatConfig):
    if ttc is None:
        return 0.0
    path = 1.0 if miss <= c.ego_half_width + c.margin else math.exp(-(miss - c.ego_half_width - c.margin) / 0.7)
    return 1 / (1 + math.exp(-(c.warning_ttc - ttc) / 0.4)) * path * min(1.0, confidence / c.min_confidence)


class TrajectoryTracker:
    def __init__(self, c=ThreatConfig):
        self.c = c
        self.history = defaultdict(list)
        self.on, self.off, self.raised = defaultdict(int), defaultdict(int), set()

    def update(self, t, objects):
        """objects: [{id, x, z, half, ...}] -> one judgement per object with enough history."""
        c, out, seen = self.c, [], set()
        for o in objects:
            if not (o["z"] > 0.3 and math.isfinite(o["x"]) and math.isfinite(o["z"])):
                continue
            seen.add(o["id"])
            h = self.history[o["id"]]
            h.append((t, o["x"], o["z"]))
            h[:] = [p for p in h if t - p[0] <= c.window]
            span = h[-1][0] - h[0][0]
            if len(h) < c.min_samples or span < c.min_span:
                continue
            ts = [p[0] for p in h]
            fx, fz = robust_fit(ts, [p[1] for p in h]), robust_fit(ts, [p[2] for p in h])
            if fx is None or fz is None:
                continue
            vx, vz = fx[0], fz[0]
            if abs(vz) > c.max_speed or abs(vx) > c.max_lateral_speed:
                continue
            x, z = fx[1], fz[1]
            toward = vz <= -c.min_closing
            ttc = max(0.0, z) / -vz if toward else None
            miss = None
            if ttc is not None:
                xa = x + vx * ttc
                miss = max(0.0, (0.0 if x * xa <= 0 else min(abs(x), abs(xa))) - o["half"])
            conf = min(1.0, span / c.window) / (1 + fz[2] / 0.5 + fx[2] / 0.3)
            now = ttc is not None and ttc <= c.horizon and miss <= c.ego_half_width + c.margin and conf >= c.min_confidence
            if now:
                self.on[o["id"]] += 1
                self.off[o["id"]] = 0
            else:
                self.off[o["id"]] += 1
                self.on[o["id"]] = 0
            if self.on[o["id"]] >= c.raise_frames:
                self.raised.add(o["id"])
            if self.off[o["id"]] >= c.clear_frames:
                self.raised.discard(o["id"])
            course = o["id"] in self.raised
            level = None
            if course and ttc is not None:
                level = "danger" if ttc <= c.danger_ttc else "warn" if ttc <= c.warning_ttc else None
            out.append(dict(o, x=x, z=z, vx=vx, vz=vz, ttc=ttc, miss=miss, on_course=course, course_now=now,
                            level=level, confidence=conf, risk=object_risk(ttc, miss, conf, c)))
        for i in list(self.history):
            if i not in seen and self.history[i] and t - self.history[i][-1][0] > c.window:
                del self.history[i]
                self.on.pop(i, None), self.off.pop(i, None)
                self.raised.discard(i)
        return out


class Kalman2D:
    """Constant-velocity Kalman filter per track on (x, z), as BEVWorld filters its tracks before TrajectoryTracker
    sees them. Measurement noise grows with distance (sigma_z = 0.1 z + 0.2 m, sigma_x = 0.05 z + 0.15 m);
    process noise: white acceleration of 4 m/s^2."""

    def __init__(self, x, z, t):
        self.s = np.array([x, z, 0.0, 0.0])
        self.P = np.diag([1.0, (0.1 * z + 0.2) ** 2, 25.0, 25.0])
        self.t = t

    def update(self, x, z, t):
        dt = max(1e-3, t - self.t)
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = 4.0**2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + G @ G.T * q
        Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([(0.05 * z + 0.15) ** 2, (0.1 * z + 0.2) ** 2])
        y = np.array([x, z]) - Hm @ self.s
        S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P
        return float(self.s[0]), float(self.s[1])


# ----------------------------------------------------------------------------- per clip


class DepthModel:
    def __init__(self, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch, self.device = torch, device
        self.proc = AutoImageProcessor.from_pretrained(DAV2_NAME)
        self.model = AutoModelForDepthEstimation.from_pretrained(DAV2_NAME).to(device).eval()

    def __call__(self, bgr):
        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            d = self.model(**inp).predicted_depth
        d = torch.nn.functional.interpolate(d[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return d[0, 0].float().cpu().numpy()


def box_depth(depth, box):
    """Median metric depth of the lower-middle part of the box."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    r0, r1 = int(y1 + 0.5 * h), int(math.ceil(y1 + 0.9 * h))
    c0, c1 = int(x1 + 0.25 * w), int(math.ceil(x1 + 0.75 * w))
    H, W = depth.shape
    patch = depth[max(0, r0) : min(H, max(r1, r0 + 1)), max(0, c0) : min(W, max(c1, c0 + 1))]
    return float(np.median(patch)) if patch.size else None


def detect_clip(path, yolo_path, device, stride=2, start=0.0, depth_model=None, conf=0.25):
    """Detection + ByteTrack (+ Depth Anything per box). Returns frames, video info, timings."""
    from ultralytics import YOLO

    yolo = YOLO(yolo_path)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(round(start * fps))
    if first > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, i, t_det, t_dep = [], first, 0.0, 0.0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if (i - first) % stride == 0:
            t0 = time.time()
            r = yolo.track(img, persist=True, tracker="bytetrack.yaml", device=device, conf=conf,
                           classes=list(ROAD), verbose=False)[0]
            t_det += time.time() - t0
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                for b, c, s, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                      r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()):
                    dets.append(dict(id=int(k), cls=ROAD[int(c)], conf=float(s), box=[float(v) for v in b]))
            if depth_model is not None and dets:
                t0 = time.time()
                dm = depth_model(img)
                for d in dets:
                    d["dav2"] = box_depth(dm, d["box"])
                t_dep += time.time() - t0
            frames.append(dict(t=round(i / fps, 4), dets=dets))
        i += 1
    cap.release()
    return frames, dict(fps=fps, W=W, H=H, stride=stride), dict(detect_s=t_det, dav2_s=t_dep)


def bev_series(frames, info, source, c=ThreatConfig, fixed_horizon=None):
    """Depth source -> BEV tracks, threats and risk per frame."""
    W, H = info["W"], info["H"]
    f = focal_for(W)
    hz = VehicleHorizon(W, H, fixed=fixed_horizon)
    trk = TrajectoryTracker(c)
    kf, out = {}, []
    for fr in frames:
        t, dets = fr["t"], fr["dets"]
        horizon = hz.add(t, dets)
        objs = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            zg = ground_z((x1 + x2) / 2, y2, W, H, f, horizon) if y2 < 0.97 * H and hz.sure else None
            zd = d.get("dav2")
            z = {"ground": zg, "dav2": zd, "fused": fuse(zg, zd, f)}[source]
            if z is None:
                continue
            x = ((x1 + x2) / 2 - W / 2) / f * z
            k = kf.get(d["id"])
            if k is None or t - k.t > 0.5:
                kf[d["id"]] = Kalman2D(x, z, t)
            else:
                x, z = k.update(x, z, t)
            objs.append(dict(id=d["id"], cls=d["cls"], box=[round(v, 1) for v in d["box"]], x=x, z=z,
                             half=HALF_WIDTH[d["cls"]], z_ground=zg, z_dav2=zd))
        th = trk.update(t, objs)
        judged = {o["id"]: o for o in th}
        tracks = []
        for o in objs:
            j = judged.get(o["id"])
            row = dict(id=o["id"], cls=o["cls"], box=o["box"], x=o["x"], z=o["z"], z_ground=o["z_ground"],
                       z_dav2=o["z_dav2"])
            if j:
                row.update(x=j["x"], z=j["z"], vx=j["vx"], vz=j["vz"], ttc=j["ttc"], miss=j["miss"],
                           on_course=j["on_course"], level=j["level"], confidence=j["confidence"], risk=j["risk"])
            tracks.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        levels = [o["level"] for o in th if o["level"]]
        level = "danger" if "danger" in levels else "warn" if levels else None
        gate = any(o["on_course"] for o in th) or any(o["ttc"] is not None and o["ttc"] < c.gate_ttc for o in th)
        out.append(dict(t=t, horizon=round(horizon, 4), risk=round(max([o["risk"] for o in th], default=0.0), 4),
                        level=level, gate=gate, tracks=tracks))
    return out


def cmd_run(a):
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(Path(a.clips) / "clips.json"))
    ids = a.ids or [c["id"] for c in meta["clips"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dm = None
    for cid in ids:
        t0 = time.time()
        cache = out / f"{cid}_dets.json"
        if cache.exists() and not a.redetect:  # detections + Depth Anything per box, from an earlier run
            frames, info, tim = json.loads(cache.read_text()).values()
        else:
            if dm is None:
                dm = DepthModel(device)
                dm(np.zeros((360, 640, 3), np.uint8))  # warm-up
            frames, info, tim = detect_clip(Path(a.clips) / f"clip_{cid}.mp4", a.yolo, device, a.stride,
                                            depth_model=dm)
            cache.write_text(json.dumps(dict(frames=frames, info=info, timings=tim)))
        for src in SOURCES:
            t1 = time.time()
            series = bev_series(frames, info, src)
            tim[f"bev_{src}_s"] = time.time() - t1
            (out / f"{cid}_{src}.json").write_text(json.dumps(dict(
                clip=cid, source=src, video=info, hfov_deg=HFOV_DEG, focal_px=focal_for(info["W"]),
                camera_height=CAM_HEIGHT, timings=tim, frames=series)))
        tim["total_s"] = tim["detect_s"] + tim["dav2_s"] + sum(tim[f"bev_{x}_s"] for x in SOURCES)
        tim["frames"] = len(frames)
        (out / f"{cid}_timing.json").write_text(json.dumps(tim))
        print(cid, {k: round(v, 2) if isinstance(v, float) else v for k, v in tim.items()}, flush=True)


# ----------------------------------------------------------------------------- comparison on the demo clips


def outcome(label, anchor, alert, first_warn):
    """webui/index.html outcome(): before an alert time minus 0.5 s = too early (a false alarm)."""
    if label == 1:
        if first_warn is None:
            return "MISSED"
        if alert is not None and first_warn < alert - 0.5:
            return "TOO EARLY"
        return "ON TIME"
    return "CORRECT" if first_warn is None else "FALSE ALARM"


def load_series(jdir, cid, src):
    p = Path(jdir) / f"{cid}_{src}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_compare(a):
    meta = json.load(open(Path(a.clips) / "clips.json"))
    th = meta["thresholds"]["student_kd"]
    rows = []
    for c in meta["clips"]:
        cid, anchor, alert, label = c["id"], c["anchor"], c["alert"], c["label"]
        s = c["series"]["student_kd"]
        vit = [(t, v) for t, v in zip(s["t"], s["v"]) if t <= anchor + 1e-6]
        vit_warn = next((t for t, v in vit if v >= th["warn"] and v > 0), None)
        row = dict(id=cid, label=label, event=anchor, alert=alert, vit_warn=vit_warn,
                   vit_peak=max(v for _, v in vit), vit=outcome(label, anchor, alert, vit_warn))
        for src in SOURCES:
            d = load_series(a.json, cid, src)
            if d is None:
                continue
            fr = [f for f in d["frames"] if f["t"] <= anchor + 1e-6]
            w = next((f["t"] for f in fr if f["level"]), None)
            row[f"{src}_warn"], row[f"{src}_peak"] = w, max((f["risk"] for f in fr), default=0.0)
            row[src] = outcome(label, anchor, alert, w)
            # Fusions on the ViT's time grid: the BEV gate counts if it was on in the last 0.3 s.
            def gate_at(t):
                return any(f["gate"] for f in fr if t - 0.3 <= f["t"] <= t + 1e-6)

            def bev_warn_by(t):
                return w is not None and w <= t + 1e-6

            and_w = next((t for t, v in vit if v >= th["warn"] and gate_at(t)), None)
            or_w = next((t for t, v in vit if v >= th["warn"] or bev_warn_by(t)), None)
            if w is not None and (or_w is None or w < or_w):
                or_w = w
            row[f"and_{src}_warn"], row[f"and_{src}"] = and_w, outcome(label, anchor, alert, and_w)
            row[f"or_{src}_warn"], row[f"or_{src}"] = or_w, outcome(label, anchor, alert, or_w)
        rows.append(row)
    good = {"ON TIME", "CORRECT"}
    summary = {}
    for k in ["vit"] + [p + s for s in SOURCES for p in ("", "and_", "or_")]:
        if k in rows[0]:
            summary[k] = dict(good=sum(r[k] in good for r in rows), of=len(rows),
                              missed=sum(r[k] == "MISSED" for r in rows), early=sum(r[k] == "TOO EARLY" for r in rows),
                              false_alarm=sum(r[k] == "FALSE ALARM" for r in rows))
    sanity = depth_sanity(a)
    Path(a.out).write_text(json.dumps(dict(rows=rows, summary=summary, sanity=sanity), indent=1))
    for r in rows:
        print(r)
    print(json.dumps(summary, indent=1))
    print(json.dumps(sanity, indent=1))


def depth_sanity(a):
    """Lead car distance per source, and against the app's own ground-plane BEV (webui/data/bev.js, simulator replay
    of the iOS app on two clips: its `chosen` vehicle)."""
    out = {}
    app = {}
    bev_js = Path(a.clips) / "bev.js"
    if bev_js.exists():
        txt = bev_js.read_text()
        app = json.loads(txt[txt.index("{") : txt.rstrip().rstrip(";").rindex("}") + 1])
    meta = json.load(open(Path(a.clips) / "clips.json"))
    for c in meta["clips"]:
        d = load_series(a.json, c["id"], "fused")
        if d is None:
            continue
        lead = []  # (t, z_ground, z_dav2) of the nearest vehicle within +-1.5 m of our centre line
        for f in d["frames"]:
            cand = [k for k in f["tracks"] if k["cls"] in ("car", "truck", "bus") and abs(k["x"]) < 1.5]
            if cand:
                k = min(cand, key=lambda k: k["z"])
                lead.append((f["t"], k["z_ground"], k["z_dav2"]))
        both = [(g, v) for _, g, v in lead if g is not None and v is not None]
        row = dict(lead_frames=len(lead), ground_missing=sum(g is None for _, g, _ in lead))
        if both:
            g, v = np.array(both).T
            row.update(median_ground=float(np.median(g)), median_dav2=float(np.median(v)),
                       median_ratio_dav2_over_ground=float(np.median(v / g)),
                       median_abs_diff=float(np.median(np.abs(v - g))))
        if c["id"] in app:
            chosen = [(f["t"], v["z"]) for f in app[c["id"]]["frames"] for v in f["vehicles"] if v.get("chosen")]
            pairs = []
            for t, z in chosen:
                near = [(abs(t - lt), g, v) for lt, g, v in lead if abs(t - lt) < 0.07]
                if near:
                    _, g, v = min(near)
                    pairs.append((z, g, v))
            if pairs:
                row["app_pairs"] = len(pairs)
                row["app_median"] = float(np.median([p[0] for p in pairs]))
                gs = [(p[0], p[1]) for p in pairs if p[1] is not None]
                row["ground_vs_app_median_abs_diff"] = float(np.median([abs(x - y) for x, y in gs])) if gs else None
                row["dav2_vs_app_median_abs_diff"] = float(np.median([abs(p[0] - p[2]) for p in pairs if p[2]]))
                row["dav2_over_app_median_ratio"] = float(np.median([p[2] / p[0] for p in pairs if p[2]]))
        out[c["id"]] = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
    return out


# ----------------------------------------------------------------------------- reality view video

RED, ORANGE, GREEN, GREY, WHITE = (60, 60, 235), (40, 160, 245), (90, 200, 90), (150, 150, 150), (240, 240, 240)
BLUE, PURPLE = (235, 160, 60), (220, 90, 200)


def draw_bev(frame, size, scale=13.0, zmax=30.0):
    img = np.full((size, size, 3), 28, np.uint8)
    ox, oy = size // 2, size - 44  # ego front bumper

    def P(x, z):
        return int(round(ox + x * scale)), int(round(oy - z * scale))

    for z in range(5, int(zmax) + 1, 5):
        cv2.line(img, P(-30, z), P(30, z), (45, 45, 45), 1)
        cv2.putText(img, f"{z} m", (4, P(0, z)[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREY, 1, cv2.LINE_AA)
    for lx in (-5.25, -1.75, 1.75, 5.25):  # 3.5 m lanes
        for z0 in np.arange(0, zmax, 3):
            cv2.line(img, P(lx, z0), P(lx, z0 + 1.5), (110, 110, 110), 1)
    c = ThreatConfig
    w = c.ego_half_width + c.margin
    over = img.copy()
    cv2.rectangle(over, P(-w, zmax), P(w, 0), (70, 70, 120), -1)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    cv2.rectangle(img, P(-0.9, 0), P(0.9, -3.0), WHITE, -1)  # ego
    for k in frame["tracks"]:
        if k["z"] > zmax + 5:
            continue
        hw, ln = HALF_WIDTH[k["cls"]], LENGTH[k["cls"]]
        col = RED if k.get("on_course") else ORANGE if k.get("ttc") is not None else GREY
        cv2.rectangle(img, P(k["x"] - hw, k["z"]), P(k["x"] + hw, k["z"] + ln), col, -1 if k.get("on_course") else 2)
        if "vz" in k:
            cv2.arrowedLine(img, P(k["x"], k["z"]), P(k["x"] + k["vx"], k["z"] + k["vz"]), col, 2, tipLength=0.25)
        if k.get("ttc") is not None and k["ttc"] < 6:
            x0, y0 = P(k["x"] + hw, k["z"] + 1.0)
            cv2.putText(img, f"{k['ttc']:.1f}s", (min(x0 + 3, size - 40), y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        RED if k.get("on_course") else WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "top-down, metres (red: collision course, labels: TTC)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                WHITE, 1, cv2.LINE_AA)
    return img


def draw_strip(w, h, t, meta_clip, bev, vit, th_vit):
    img = np.full((h, w, 3), 245, np.uint8)
    L, R, T, B = 50, w - 15, 18, h - 22
    dur = meta_clip["duration"]

    def X(tt):
        return int(L + (R - L) * tt / dur)

    def Y(v):
        return int(B - (B - T) * v)

    cv2.rectangle(img, (L, T), (R, B), (220, 220, 220), 1)
    for s in range(0, int(dur) + 1):
        cv2.putText(img, f"{s}", (X(s) - 4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.line(img, (L, Y(th_vit)), (R, Y(th_vit)), PURPLE, 1, cv2.LINE_AA)
    cv2.line(img, (L, Y(0.5)), (R, Y(0.5)), BLUE, 1, cv2.LINE_AA)
    if meta_clip["label"] == 1:
        cv2.line(img, (X(meta_clip["anchor"]), T), (X(meta_clip["anchor"]), B), RED, 2)
        cv2.putText(img, "crash", (X(meta_clip["anchor"]) + 3, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, RED, 1)
        if meta_clip["alert"] is not None:
            xa = X(meta_clip["alert"])
            for y in range(T, B, 6):
                cv2.line(img, (xa, y), (xa, y + 3), (60, 60, 200), 1)
            cv2.putText(img, "alert", (xa + 3, T + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 200), 1)
    for series, col in ((vit, PURPLE), (bev, BLUE)):
        pts = np.array([(X(tt), Y(v)) for tt, v in series if tt <= t], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    cv2.line(img, (X(t), T), (X(t), B), (40, 40, 40), 1)
    cv2.putText(img, "risk", (6, T + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "BEV physics", (L + 8, T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLUE, 1, cv2.LINE_AA)
    cv2.putText(img, "ViT student_kd", (L + 120, T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, PURPLE, 1, cv2.LINE_AA)
    return img


def cmd_render(a):
    meta = json.load(open(Path(a.clips) / "clips.json"))
    clips = {c["id"]: c for c in meta["clips"]}
    th_vit = meta["thresholds"]["student_kd"]["warn"]
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        d = load_series(a.json, cid, a.source)
        c = clips[cid]
        frames = d["frames"]
        bev_curve = [(f["t"], f["risk"]) for f in frames]
        vit = list(zip(c["series"]["student_kd"]["t"], c["series"]["student_kd"]["v"]))
        cap = cv2.VideoCapture(str(Path(a.clips) / f"clip_{cid}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        CW, CH, BS, SH = 768, 432, 432, 150
        Wt, Ht = CW + BS, CH + SH
        path = out / f"reality_{cid}_{a.source}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wt}x{Ht}",
                               "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                               "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        key_t = a.key.get(cid) if isinstance(a.key, dict) else None
        if key_t is None:
            key_t = (c["alert"] + c["anchor"]) / 2 if c["label"] == 1 and c["alert"] else 5.0
        best_key, i = None, 0
        ftimes = np.array([f["t"] for f in frames])
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = i / fps
            j = int(np.searchsorted(ftimes, t + 1e-6) - 1)
            fr = frames[max(0, j)]
            sx, sy = CW / img.shape[1], CH / img.shape[0]
            cam = cv2.resize(img, (CW, CH))
            for k in fr["tracks"]:
                x1, y1, x2, y2 = k["box"]
                col = RED if k.get("on_course") else ORANGE if k.get("ttc") is not None else GREEN
                p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                cv2.rectangle(cam, p1, p2, col, 2)
                lab = f"#{k['id']} {k['cls']} {k['z']:.0f}m" + (f" {k['ttc']:.1f}s" if k.get("ttc") is not None and k["ttc"] < 10 else "")
                cv2.putText(cam, lab, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            hy = int(fr["horizon"] * CH)
            cv2.line(cam, (0, hy), (40, hy), (200, 200, 0), 1)
            vit_now = next((v for tt, v in reversed(vit) if tt <= t), 0.0)
            status = []
            if fr["level"]:
                status.append((f"BEV {fr['level'].upper()}", RED))
            if vit_now >= th_vit:
                status.append(("ViT WARN", PURPLE))
            y = 26
            cv2.putText(cam, f"#{cid} {'collision' if c['label'] else 'normal'}  t={t:4.1f}s  BEV risk {fr['risk']:.2f}  ViT {vit_now:.2f}",
                        (10, CH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2, cv2.LINE_AA)
            for txt, col in status:
                cv2.putText(cam, txt, (CW - 190, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
                y += 28
            bev = draw_bev(fr, BS)
            strip = draw_strip(Wt, SH, t, c, bev_curve, vit, th_vit)
            canvas = np.vstack([np.hstack([cam, bev]), strip])
            ff.stdin.write(canvas.tobytes())
            if best_key is None or abs(t - key_t) < best_key[0]:
                best_key = (abs(t - key_t), canvas.copy())
            i += 1
        ff.stdin.close()
        ff.wait()
        cv2.imwrite(str(out / f"reality_{cid}_{a.source}.png"), best_key[1])
        print("wrote", path, flush=True)


# ----------------------------------------------------------------------------- official Nexar test (Colab)


def test_videos(data_dir):
    rows = []
    for part in ("test-public", "test-private"):
        for label, name in ((1, "positive"), (0, "negative")):
            for p in sorted((Path(data_dir) / part / name).glob("*.mp4")):
                cid = f"{int(p.stem):05d}" if p.stem.isdigit() else p.stem
                rows.append(dict(id=cid, path=str(p), label=label, part=part))
    return rows


def cmd_nexar(a):
    """Per-clip BEV risk series on the official test clips (only the last `--last` s: the score is the risk at the
    clip's end, and the fit needs 1.2 s). Resumable: one small JSON per clip; stops at the minute cap."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out) / "series"
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in test_videos(a.data) if not (out / f"{r['id']}.json").exists()]
    print(f"{len(rows)} test clips left", flush=True)
    dm = DepthModel(device) if "dav2" in a.depth or "fused" in a.depth else None
    started = time.time()
    for n, r in enumerate(rows):
        if (time.time() - started) / 60 > a.minutes:
            print(f"stopping at the {a.minutes}-minute cap; run again to resume", flush=True)
            return 2
        cap = cv2.VideoCapture(r["path"])
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        frames, info, tim = detect_clip(r["path"], a.yolo, device, a.stride, start=max(0.0, dur - a.last),
                                        depth_model=dm)
        rec = dict(id=r["id"], label=r["label"], part=r["part"], t=[f["t"] for f in frames], timings=tim)
        for src in a.depth:
            s = bev_series(frames, info, src)
            rec[src] = dict(risk=[f["risk"] for f in s], level=[f["level"] for f in s], gate=[f["gate"] for f in s])
        (out / f"{r['id']}.json").write_text(json.dumps(rec))
        if n % 50 == 0:
            el = time.time() - started
            print(f"{n + 1}/{len(rows)} clips, {el / (n + 1):.1f} s/clip, {el / 60:.1f} min", flush=True)
    print("ALL CLIPS DONE", flush=True)
    return 0


def cmd_score(a):
    """Official mAP with the ViT reports' own code path: fcw_student.official (Nexar's solution.csv grouping)."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, "work")
    import fcw_student as S

    recs = [json.loads(p.read_text()) for p in sorted((Path(a.out) / "series").glob("*.json"))]
    vit = json.load(open(a.vit_scores)) if a.vit_scores and Path(a.vit_scores).exists() else None
    report = {}
    for src in a.depth:
        last, peak1 = {}, {}
        gate = {}
        for r in recs:
            if src not in r or not r["t"]:
                continue
            t_end = r["t"][-1]
            last[r["id"]] = r[src]["risk"][-1]
            peak1[r["id"]] = max(v for t, v in zip(r["t"], r[src]["risk"]) if t >= t_end - 1.0)
            gate[r["id"]] = any(g for t, g in zip(r["t"], r[src]["gate"]) if t >= t_end - 0.3)
        report[f"bev_{src} (risk at end)"] = S.official(last, a.data + "/solution.csv")
        report[f"bev_{src} (max of last 1 s)"] = S.official(peak1, a.data + "/solution.csv")
        if vit:
            report[f"vit x bev_{src} gate"] = S.official(
                {k: v * (1.0 if gate.get(k) else 0.5) for k, v in vit.items()}, a.data + "/solution.csv")
            report[f"max(vit, bev_{src})"] = S.official({k: max(v, last.get(k, 0.0)) for k, v in vit.items()},
                                                        a.data + "/solution.csv")
    if vit:
        report["vit (student_kd)"] = S.official(vit, a.data + "/solution.csv")
    Path(a.out, "report_bev_official.json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(k, {m: round(x, 4) if isinstance(x, float) else x for m, x in v.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--clips", default=str(HERE.parent.parent / "webui" / "data"))
    p.add_argument("--out", default=str(HERE.parent / "results" / "fcw" / "bev" / "json"))
    p.add_argument("--ids", nargs="*")
    p.add_argument("--yolo", default=YOLO_PATH)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--redetect", action="store_true", help="run the detector and Depth Anything again")
    p = sub.add_parser("compare")
    p.add_argument("--clips", default=str(HERE.parent.parent / "webui" / "data"))
    p.add_argument("--json", default=str(HERE.parent / "results" / "fcw" / "bev" / "json"))
    p.add_argument("--out", default=str(HERE.parent / "results" / "fcw" / "bev" / "compare.json"))
    p = sub.add_parser("render")
    p.add_argument("--clips", default=str(HERE.parent.parent / "webui" / "data"))
    p.add_argument("--json", default=str(HERE.parent / "results" / "fcw" / "bev" / "json"))
    p.add_argument("--outdir", default=str(HERE.parent / "results" / "fcw" / "bev"))
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--source", default="dav2", choices=SOURCES)
    p.add_argument("--key", type=json.loads, default={}, help='keyframe times, e.g. {"00665": 7.0}')
    for name in ("nexar", "score"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="work/nexar")
        p.add_argument("--out", required=True)
        p.add_argument("--depth", nargs="+", default=list(SOURCES), choices=SOURCES)
        p.add_argument("--yolo", default="work/bev/BDD100K-yolo26s.pt")
        p.add_argument("--stride", type=int, default=2)
        p.add_argument("--last", type=float, default=4.0)
        p.add_argument("--minutes", type=float, default=50)
        p.add_argument("--vit-scores")
    for p in sub.choices.values():
        p.add_argument("--hfov", type=float, default=HFOV_DEG, help="assumed horizontal field of view, degrees")
    a = ap.parse_args()
    globals()["HFOV_DEG"] = a.hfov
    sys.exit({"run": cmd_run, "compare": cmd_compare, "render": cmd_render, "nexar": cmd_nexar,
              "score": cmd_score}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
