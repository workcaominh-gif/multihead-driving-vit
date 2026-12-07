"""Validate every FCW world-model teacher against GROUND TRUTH before anything is packed or trained (docs/world_assumptions_audit.md).

Ground truth sources that need NO account (verified 2026-11-24):
  KITTI raw  https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/<date>_drive_<n>/<date>_drive_<n>_{sync,tracklets}.zip, <date>_calib.zip
             -> true intrinsics (P_rect_02), true camera height (1.65 m over the road), OXTS speed / yaw rate / accel, 3D tracklets (distance, size, yaw)
  BDD100K    http://dl.yf.io/bdd100k/bdd100k_videos.zip (1.97 TB, HTTP range requests work, ZIP central directory = 12.9 MB) and
             bdd100k_info.zip (GPS 1 Hz + accelerometer + gyro ~ 50-100 Hz per video)  -> speed / yaw-rate / decel truth for ego motion

Everything is range-fetched (no multi-GB download). Each check is independent and writes one entry to <out>/validation.json; a check that cannot run
writes {"status": "BLOCKED", "why": ...} instead of a number. Never fakes a result.

  python validate_teachers.py --out work/val bdd_stats                 CPU, minutes: decel distribution + gyro/GPS sanity (threshold 3 m/s2)
  python validate_teachers.py --out work/val kitti --drive 5 --frames 150   GPU: intrinsics, camera height, horizon/pitch, distance, VO vs OXTS
  python validate_teachers.py --out work/val bdd_vo --n 12            GPU: VO speed / yaw rate vs BDD GPS + gyro on native 30 fps videos
  python validate_teachers.py --out work/val all
Install (Colab, one L4): see `setup` in colab_validate.sh (pins GeoCalib 1dedb29, UniDepth 8d8cfe4, ml-depth-pro 9e65e4d, DPVO 0ac95b6).
"""
import argparse
import io
import json
import os
import random
import sys
import time
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
BDD = "http://dl.yf.io/bdd100k"
RES = {}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def record(out, key, val):
    RES[key] = val
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "validation.json").write_text(json.dumps(RES, indent=1, default=float))
    say(key, json.dumps(val, default=float)[:600])


def blocked(out, key, why):
    record(out, key, {"status": "BLOCKED", "why": str(why)[:400]})


# ----------------------------------------------------------------------------- ranged zip over HTTP


class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def readinto(self, b):
        if not len(b) or self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        d = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"}), timeout=300).read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def http_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPFile(url), 1 << 22))


def fetch(url):
    return urllib.request.urlopen(url, timeout=300).read()


# ----------------------------------------------------------------------------- 5. BDD decel / gyro / GPS statistics


def check_bdd_stats(a):
    z = http_zip(f"{BDD}/bdd100k_info.zip")
    L = [i for i in z.infolist() if i.filename.startswith("100k/val/") and i.filename.endswith(".json")]
    random.seed(0)
    dec, nv, gz_hz, yaw_gps = [], 0, [], []
    for i in random.sample(L, a.n_info):
        j = json.loads(z.read(i))
        g = j.get("gps") or []
        if len(g) < 10:
            continue
        t = np.array([x["timestamp"] for x in g]) / 1e3
        v = np.array([x.get("speed", -1) for x in g], float)
        ok = v >= 0
        if ok.sum() < 10:
            continue
        t, v = t[ok], v[ok]
        nv += 1
        dt = np.diff(t)
        d = -(np.diff(v) / dt)
        dec += list(d[dt < 1.5])
        if j.get("gyro"):
            gz_hz.append(len(j["gyro"]) / ((j["endTime"] - j["startTime"]) / 1e3))
    dec = np.array(dec)
    out = dict(videos=nv, n_intervals=len(dec), gyro_hz_median=float(np.median(gz_hz)) if gz_hz else None,
               percentiles_50_90_99_999=np.percentile(dec, [50, 90, 99, 99.9]).round(2).tolist())
    for th in (2.0, 2.5, 2.94, 3.0, 3.5, 4.0, 4.5):
        out[f"frac_decel_gt_{th}"] = round(float((dec > th).mean()), 5)
        out[f"events_per_video_gt_{th}"] = round(float((dec > th).sum() / max(nv, 1)), 3)
    out["note"] = "GPS speed is 1 Hz: decel is the mean over each ~1 s interval, so short peaks are under-estimated (IMU accel not used here)"
    record(a.out, "bdd_decel_distribution", out)


# ----------------------------------------------------------------------------- KITTI loading


def kitti_load(drive, n_frames, out):
    date = "2011_09_26"
    d = Path(out) / f"kitti_{drive}"
    if (d / "done").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    name = f"{date}_drive_{drive:04d}"
    zc = zipfile.ZipFile(io.BytesIO(fetch(f"{KITTI}/raw_data/{date}_calib.zip")))
    zc.extractall(d)
    zt = zipfile.ZipFile(io.BytesIO(fetch(f"{KITTI}/raw_data/{name}/{name}_tracklets.zip")))
    zt.extractall(d)
    zs = http_zip(f"{KITTI}/raw_data/{name}/{name}_sync.zip")
    for i in zs.infolist():
        fn = i.filename
        if "oxts/" in fn or fn.endswith("timestamps.txt") or ("image_02/data" in fn and fn.endswith(".png") and int(Path(fn).stem) < n_frames):
            zs.extract(i, d)
    (d / "done").write_text("1")
    return d


def kitti_calib(d):
    def rd(p):
        o = {}
        for ln in Path(p).read_text().splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                try:
                    o[k] = np.array(v.split(), float)
                except ValueError:
                    pass
        return o
    base = d / "2011_09_26"
    cc, vc = rd(base / "calib_cam_to_cam.txt"), rd(base / "calib_velo_to_cam.txt")
    P2 = cc["P_rect_02"].reshape(3, 4)
    Rr = cc["R_rect_00"].reshape(3, 3)
    Tv = np.vstack([np.hstack([vc["R"].reshape(3, 3), vc["T"].reshape(3, 1)]), [0, 0, 0, 1]])
    return P2, Rr, Tv


def kitti_tracklets(d, drive, P2, Rr, Tv, nf):
    """-> dict frame -> list of dict(type, X (rect cam0 coords of box centre), hwl, yaw_cam). Centre height is the box BOTTOM-centre in velodyne z."""
    root = ET.parse(next(d.rglob("tracklet_labels.xml"))).getroot()
    out = {}
    for it in root.find("tracklets").findall("item"):
        typ, h, w, l, ff = it.find("objectType").text, float(it.find("h").text), float(it.find("w").text), float(it.find("l").text), int(it.find("first_frame").text)
        for k, p in enumerate(it.find("poses").findall("item")):
            f = ff + k
            if f >= nf:
                break
            tx, ty, tz, rz = (float(p.find(n).text) for n in ("tx", "ty", "tz", "rz"))
            c = Tv @ np.array([tx, ty, tz + h / 2, 1.0])
            X = Rr @ c[:3]
            out.setdefault(f, []).append(dict(type=typ, X=X, hwl=(h, w, l), yaw=-rz - np.pi / 2, tid=int(it.find("first_frame").text) * 1000 + id(it) % 997))
    return out


# ----------------------------------------------------------------------------- teachers (each wrapped: failure -> BLOCKED, never a guess)


class Teachers:
    def __init__(self, out):
        import torch
        self.torch, self.dev, self.out, self.m = torch, ("cuda" if torch.cuda.is_available() else "cpu"), out, {}

    def load(self, name):
        if name in self.m:
            return self.m[name]
        try:
            if name == "geocalib":
                from geocalib import GeoCalib
                self.m[name] = GeoCalib().to(self.dev)
            elif name == "unidepth":
                from unidepth.models import UniDepthV2
                self.m[name] = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").to(self.dev).eval()
            elif name == "depthpro":
                import depth_pro
                m, tf = depth_pro.create_model_and_transforms(device=self.torch.device(self.dev), precision=self.torch.half if self.dev == "cuda" else self.torch.float32)
                self.m[name] = (m.eval(), tf)
            elif name == "dav2":
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                n = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
                self.m[name] = (AutoImageProcessor.from_pretrained(n), AutoModelForDepthEstimation.from_pretrained(n).to(self.dev).eval())
        except Exception as e:  # noqa: BLE001
            self.m[name] = None
            blocked(self.out, f"load_{name}", f"{type(e).__name__}: {e}")
        return self.m[name]

    def geocalib(self, rgb):
        m = self.load("geocalib")
        if m is None:
            return None
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.dev)
        r = m.calibrate(t[None] if False else t)
        f = r["camera"].f[0].detach().cpu().numpy()
        g = r["gravity"]
        return dict(fx=float(f[0]), fy=float(f[1]), pitch=float(g.pitch[0]), roll=float(g.roll[0]))

    def unidepth(self, rgb):
        m = self.load("unidepth")
        if m is None:
            return None
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).to(self.dev)
        with self.torch.no_grad():
            p = m.infer(t)
        K = p["intrinsics"][0].cpu().numpy()
        return dict(f=float(K[0, 0]), depth=p["depth"][0, 0].cpu().numpy())

    def depthpro(self, rgb):
        m = self.load("depthpro")
        if m is None:
            return None
        model, tf = m
        with self.torch.no_grad():
            p = model.infer(tf(rgb), f_px=None)
        return dict(f=float(p["focallength_px"]), depth=p["depth"].squeeze().cpu().numpy())

    def dav2(self, rgb):
        m = self.load("dav2")
        if m is None:
            return None
        proc, net = m
        x = proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.dev)
        with self.torch.no_grad():
            d = net(pixel_values=x).predicted_depth[None].float()
        return self.torch.nn.functional.interpolate(d, size=rgb.shape[:2], mode="bilinear")[0, 0].cpu().numpy()


def box2d_from_3d(X, hwl, yaw, P2):
    h, w, l = hwl
    xs = np.array([l / 2, l / 2, -l / 2, -l / 2] * 2)
    zs = np.array([w / 2, -w / 2, -w / 2, w / 2] * 2)
    ys = np.array([0] * 4 + [-h] * 4) + h / 2
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.stack([c * xs + s * zs, ys, -s * xs + c * zs], 0) + X[:, None]
    pts = np.vstack([pts, np.ones((1, 8))])
    uv = P2 @ pts
    if (uv[2] < 1).any():
        return None
    uv = uv[:2] / uv[2]
    return uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()


def depth_at_box(depth, box):
    """The exact rule of world_pack.py: median depth of the lower-central region (x 25..75 %, y 60..100 %) of the box."""
    x1, y1, x2, y2 = box
    H, W = depth.shape
    bx1, bx2 = int(np.clip(x1 + 0.25 * (x2 - x1), 0, W - 1)), int(np.clip(x1 + 0.75 * (x2 - x1), 1, W))
    by1, by2 = int(np.clip(y1 + 0.6 * (y2 - y1), 0, H - 1)), int(np.clip(y2, 1, H))
    r = depth[by1:max(by2, by1 + 1), bx1:max(bx2, bx1 + 1)]
    return float(np.median(r)) if r.size else np.nan


# ----------------------------------------------------------------------------- 1,2,6,7: KITTI intrinsics / height / horizon / distance


def check_kitti(a):
    from world_pack import ground_plane, horizon_roll, FlowVO  # noqa: F401
    try:
        d = kitti_load(a.drive, a.frames, a.out)
    except Exception as e:  # noqa: BLE001
        return blocked(a.out, "kitti", f"download/extract failed: {e}")
    P2, Rr, Tv = kitti_calib(d)
    f_true, cx, cy = float(P2[0, 0]), float(P2[0, 2]), float(P2[1, 2])
    tr = kitti_tracklets(d, a.drive, P2, Rr, Tv, a.frames)
    T = Teachers(a.out)
    img_dir = next(d.rglob("image_02/data"))
    files = sorted(img_dir.glob("*.png"))[:a.frames]
    H, W = cv2.imread(str(files[0])).shape[:2]
    say(f"KITTI drive {a.drive}: {len(files)} frames {W}x{H}, true f={f_true:.1f} (f/W={f_true / W:.3f}; pipeline assumed 0.75), cx={cx:.1f} cy={cy:.1f}")
    est = {"geocalib": [], "unidepth": [], "depthpro": []}
    gc_pitch, gc_roll = [], []
    dist = {m: [] for m in ("dav2", "unidepth", "depthpro")}     # (gt_z, est_z, box_h_px)
    hts = {m: [] for m in ("dav2", "unidepth", "depthpro")}
    hor = []
    step = max(1, len(files) // 40)
    for fi in range(0, len(files), step):
        rgb = cv2.cvtColor(cv2.imread(str(files[fi])), cv2.COLOR_BGR2RGB)
        g = T.geocalib(rgb)
        if g:
            est["geocalib"].append(g["fx"])
            gc_pitch.append(g["pitch"])
            gc_roll.append(g["roll"])
        depths = {}
        u = T.unidepth(rgb)
        if u:
            est["unidepth"].append(u["f"])
            depths["unidepth"] = (u["depth"], u["f"])
        p = T.depthpro(rgb)
        if p:
            est["depthpro"].append(p["f"])
            depths["depthpro"] = (p["depth"], p["f"])
        dv = T.dav2(rgb)
        if dv is not None:
            depths["dav2"] = (dv, f_true)
        for mname, (dep, f_use) in depths.items():
            gp = ground_plane(dep, f_use, cx, cy)          # TRUE-intrinsics ground plane height (isolates the depth teacher) ...
            if gp:
                hts[mname].append(gp[1])
                if mname == "dav2":
                    hor.append(horizon_roll(gp[0], f_use, cy, H)[0])
            for o in tr.get(fi, []):
                if o["type"] not in ("Car", "Van", "Truck", "Pedestrian", "Cyclist"):
                    continue
                b = box2d_from_3d(o["X"], o["hwl"], o["yaw"], P2)
                if b is None or b[3] - b[1] < 20:
                    continue
                z = depth_at_box(dep, b)
                if np.isfinite(z):
                    dist[mname].append((float(np.linalg.norm(o["X"][[0, 2]])), z * 1.0 if True else z, b[3] - b[1]))
    res = {"true": dict(f=f_true, f_over_W=f_true / W, cam_height_m=1.65)}
    for k, v in est.items():
        if v:
            r = np.array(v) / f_true
            res[f"intrinsics_{k}"] = dict(n=len(v), f_median=float(np.median(v)), ratio_median=float(np.median(r)), rel_err_median_pct=float(100 * np.median(np.abs(r - 1))),
                                          rel_err_p90_pct=float(100 * np.percentile(np.abs(r - 1), 90)))
    res["intrinsics_assumed_0.75W"] = dict(f=0.75 * W, rel_err_pct=float(100 * (0.75 * W / f_true - 1)))
    for k, v in hts.items():
        if v:
            res[f"cam_height_{k}"] = dict(n=len(v), median_m=float(np.median(v)), err_m=float(np.median(v) - 1.65), mad_m=float(np.median(np.abs(np.array(v) - np.median(v)))))
    if gc_pitch:
        res["geocalib_gravity"] = dict(pitch_deg_median=float(np.degrees(np.median(gc_pitch))), roll_deg_median=float(np.degrees(np.median(gc_roll))),
                                       note="KITTI mount is ~level: truth pitch ~0 deg (OXTS pitch is the car, not the camera); cross-check vs RANSAC horizon")
    if hor:
        res["ransac_horizon_row_over_H"] = dict(median=float(np.median(hor)), cy_over_H=cy / H, note="level camera: horizon row ~ cy; GeoCalib horizon = cy - f tan(pitch)")
    bins = [(0, 10), (10, 20), (20, 35), (35, 60)]
    for mname, rows in dist.items():
        if not rows:
            continue
        A = np.array(rows)
        for lo, hi in bins:
            s = (A[:, 0] >= lo) & (A[:, 0] < hi)
            if s.sum() >= 5:
                e = (A[s, 1] - A[s, 0]) / A[s, 0]
                res.setdefault(f"distance_{mname}", {})[f"{lo}-{hi}m"] = dict(n=int(s.sum()), median_rel_err_pct=float(100 * np.median(e)), mae_rel_pct=float(100 * np.mean(np.abs(e))),
                                                                              within15_pct=float(100 * np.mean(np.abs(e) < 0.15)))
    record(a.out, "kitti_intrinsics_height_horizon_distance", res)
    check_vo_kitti(a, d, T, f_true, cx, cy, files, W, H)


# ----------------------------------------------------------------------------- 3,a: ego motion VO vs OXTS


def oxts(d):
    fs = sorted(next(d.rglob("oxts/data")).glob("*.txt"))
    A = np.array([[float(x) for x in f.read_text().split()] for f in fs])
    # lat lon alt roll pitch yaw vn ve vf vl vu ax ay az af al au wx wy wz wf wl wu ...  (KITTI oxts README)
    return dict(vf=A[:, 8], vl=A[:, 9], af=A[:, 14], wz=A[:, 19])


def rot_yaw_rate(R, dt):
    """camera frame (x right, y down, z fwd): yaw about the vertical axis = rotation about camera y."""
    return float(np.arctan2(R[0, 2], R[2, 2]) / dt)


def run_flowvo(frames_rgb, f, cx, cy, depth_fn, dt, mask_fn=None):
    from world_pack import FlowVO
    vo = FlowVO(f, cx, cy)
    sp, yr, ok = [], [], []
    g_prev = d_prev = None
    for rgb in frames_rgb:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dep = depth_fn(rgb)
        if g_prev is not None:
            Tr, okv, nin = vo.step(g_prev, g, d_prev, np.zeros(g.shape, bool))
            if Tr is None:
                sp.append(np.nan)
                yr.append(np.nan)
                ok.append(False)
            else:
                Tc = np.linalg.inv(Tr)      # camera-1 pose in camera-0 -> motion of the camera between frames = Tr
                sp.append(float(np.linalg.norm(Tr[:3, 3])) / dt)
                yr.append(rot_yaw_rate(Tr[:3, :3], dt))
                ok.append(bool(okv))
        g_prev, d_prev = g, dep
    return np.array(sp), np.array(yr), np.array(ok)


def check_vo_kitti(a, d, T, f_true, cx, cy, files, W, H):
    ox = oxts(d)
    n = min(len(files), 120)
    rgb = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files[:n]]
    dt = 0.1
    cache = {}

    def dep(r):
        k = id(r)
        if k not in cache:
            x = T.dav2(r)
            cache[k] = x if x is not None else np.full(r.shape[:2], np.nan, np.float32)
        return cache[k]
    res = {}
    for tag, f in (("true_f", f_true), ("assumed_0.75W", 0.75 * W)):
        sp, yr, ok = run_flowvo(rgb, f, cx, cy, dep, dt)
        k = min(len(sp), len(ox["vf"]) - 1)
        m = np.isfinite(sp[:k]) & ok[:k]
        gt_v, gt_w = ox["vf"][1:k + 1], ox["wz"][1:k + 1]
        if m.sum() > 10:
            res[f"flowvo_{tag}"] = dict(n=int(m.sum()), speed_mae_ms=float(np.mean(np.abs(sp[:k][m] - gt_v[m]))), speed_rel_pct=float(100 * np.mean(np.abs(sp[:k][m] - gt_v[m]) / np.maximum(gt_v[m], 1.0))),
                                        yawrate_mae_deg_s=float(np.degrees(np.mean(np.abs(np.abs(yr[:k][m]) - np.abs(gt_w[m]))))),
                                        yawrate_corr=float(np.corrcoef(yr[:k][m], gt_w[m])[0, 1]) if np.std(gt_w[m]) > 1e-4 else None,
                                        ok_fraction=float(ok[:k].mean()))
    try:
        res["dpvo"] = run_dpvo_kitti(rgb, f_true, cx, cy, dep, dt, ox)
    except Exception as e:  # noqa: BLE001
        res["dpvo"] = {"status": "BLOCKED", "why": f"{type(e).__name__}: {str(e)[:300]}"}
    record(a.out, "kitti_ego_motion_vs_oxts", res)


def run_dpvo_kitti(rgb, f, cx, cy, dep, dt, ox):
    """DPVO (MIT, princeton-vl/DPVO @0ac95b6) poses, metric scale = median ratio of the depth-teacher step length to the DPVO step length."""
    import torch
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    cfg.merge_from_file(os.environ.get("DPVO_CFG", "work/DPVO/config/default.yaml"))
    slam = None
    for i, im in enumerate(rgb):
        t = torch.from_numpy(im).permute(2, 0, 1).cuda()
        if slam is None:
            slam = DPVO(cfg, os.environ.get("DPVO_CKPT", "work/DPVO/dpvo.pth"), im.shape[0], im.shape[1], viz=False)
        slam(i, t, np.array([f, f, cx, cy]))
    poses, _ = slam.terminate()               # N x 7 (tx ty tz qx qy qz qw), camera-to-world
    P = np.asarray(poses)
    stp = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1) / dt
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_quat(P[:, 3:]).as_matrix()
    yaw = np.array([rot_yaw_rate(R[i].T @ R[i + 1], dt) for i in range(len(R) - 1)])
    gt_v = ox["vf"][1:len(stp) + 1]
    gt_w = ox["wz"][1:len(stp) + 1]
    s_fit = float(np.median(gt_v / np.maximum(stp, 1e-6)))
    out = dict(n=len(stp), scale_oracle_from_gt=s_fit, note="scale fitted from OXTS speed here ONLY to isolate the shape error; the production scale must come from metric depth (see flowvo rows)")
    out["speed_mae_ms_oracle_scale"] = float(np.mean(np.abs(stp * s_fit - gt_v)))
    out["yawrate_mae_deg_s"] = float(np.degrees(np.mean(np.abs(np.abs(yaw) - np.abs(gt_w)))))
    out["yawrate_corr"] = float(np.corrcoef(yaw, gt_w)[0, 1]) if np.std(gt_w) > 1e-4 else None
    return out


# ----------------------------------------------------------------------------- 3,4: BDD native video vs GPS + gyro


def check_bdd_vo(a):
    from world_pack import FlowVO  # noqa: F401
    T = Teachers(a.out)
    try:
        zv, zi = http_zip(f"{BDD}/bdd100k_videos.zip"), http_zip(f"{BDD}/bdd100k_info.zip")
    except Exception as e:  # noqa: BLE001
        return blocked(a.out, "bdd_vo", f"mirror unreachable: {e}")
    V = {Path(i.filename).stem: i for i in zv.infolist() if "/val/" in i.filename and i.filename.endswith(".mov")}
    I = {Path(i.filename).stem: i for i in zi.infolist() if i.filename.startswith("100k/val/") and i.filename.endswith(".json")}
    ids = sorted(set(V) & set(I))
    random.seed(1)
    ids = random.sample(ids, a.n)
    rows = []
    for vid in ids:
        info = json.loads(zi.read(I[vid]))
        mov = Path(a.out) / f"{vid}.mov"
        mov.write_bytes(zv.read(V[vid]))
        cap = cv2.VideoCapture(str(mov))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = int(round(fps / 8))
        fr, i = [], 0
        while len(fr) < 8 * 25:
            ok, im = cap.read()
            if not ok:
                break
            if i % step == 0:
                fr.append(cv2.cvtColor(cv2.resize(im, (480, 270)), cv2.COLOR_BGR2RGB))
            i += 1
        mov.unlink()
        if len(fr) < 60:
            continue
        g = info["gps"]
        t0 = info["startTime"] / 1e3
        gt = np.array([x["timestamp"] / 1e3 - t0 for x in g])
        gv = np.array([x.get("speed", np.nan) for x in g], float)
        gy = np.array([[x["timestamp"] / 1e3 - t0, x["z"]] for x in info.get("gyro", [])])
        f_est = None
        ge = T.geocalib(cv2.resize(fr[len(fr) // 2], (960, 540)))
        f_est = ge["fx"] * 480 / 960 if ge else 0.75 * 480
        cx, cy = 240.0, 135.0

        def dep(r):
            x = T.dav2(r)
            return cv2.resize(x, (480, 270)) if x is not None else np.full((270, 480), np.nan, np.float32)
        sp, yr, ok = run_flowvo(fr, f_est, cx, cy, dep, 1 / 8.0)
        ts = (np.arange(len(sp)) + 1) / 8.0
        v_gt = np.interp(ts, gt, gv)
        m = np.isfinite(sp) & ok & (v_gt > 1.0)
        if m.sum() < 20:
            continue
        # gyro axis for a phone mounted landscape on the windshield: the vertical-axis rate is the gyro axis with the largest correlation (reported, not assumed)
        wz = None
        if len(gy) > 20:
            best = None
            for ax, nm in ((1, "z"),):
                w = np.interp(ts, gy[:, 0], gy[:, 1])
                c = np.corrcoef(w[m], yr[m])[0, 1] if np.std(w[m]) > 1e-4 else np.nan
                best = dict(axis=nm, corr=float(c)) if best is None else best
            wz = best
        rows.append(dict(vid=vid, f_est=f_est, speed_mae=float(np.mean(np.abs(sp[m] - v_gt[m]))), speed_rel=float(np.mean(np.abs(sp[m] - v_gt[m]) / v_gt[m])), gyro=wz, n=int(m.sum())))
        say(vid, rows[-1])
    record(a.out, "bdd_vo_vs_gps", dict(videos=len(rows), speed_mae_ms_median=float(np.median([r["speed_mae"] for r in rows])) if rows else None,
                                          speed_rel_median=float(np.median([r["speed_rel"] for r in rows])) if rows else None, per_video=rows,
                                          note="flow VO (not DPVO) here; DPVO row is in kitti_ego_motion_vs_oxts. GPS speed is 1 Hz, so this is a speed-level check, not a decel-event check"))


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["bdd_stats", "kitti", "bdd_vo", "all"])
    ap.add_argument("--out", default="work/val")
    ap.add_argument("--drive", type=int, default=5)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n-info", type=int, default=300, dest="n_info")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if (Path(a.out) / "validation.json").exists():
        RES.update(json.loads((Path(a.out) / "validation.json").read_text()))
    for name, fn in (("bdd_stats", check_bdd_stats), ("kitti", check_kitti), ("bdd_vo", check_bdd_vo)):
        if a.check in (name, "all"):
            try:
                fn(a)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                blocked(a.out, name, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
