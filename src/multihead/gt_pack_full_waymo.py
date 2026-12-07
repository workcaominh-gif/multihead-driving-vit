"""FULL-superset Waymo Open v2.0.1 packer: every useful label once (keys documented in docs/full_shard_format.md).

  python gt_pack_full_waymo.py --split training   --out $D/world_gt/full/waymo_train --part 0/4 --workers 4
  python gt_pack_full_waymo.py --split validation --out $D/world_gt/full/waymo_val   --part 0/4 --workers 4
  python gt_pack_full_waymo.py --one <segment> --split validation --out DIR            (single segment, used by the checks)

Superset of gt_pack_waymo.py: every key `gt_data.Seg` reads is written with the SAME meaning, crop and resize (FRONT 224x384, rows 16..240 of the 384x256 image;
`obj` = same filter and 22 columns; `depth` = same front-camera TOP+FRONT lidar min-depth). New keys are added next to them (c2..c5 images, objx, box2d,
cbox, keypoints, camera / lidar segmentation, depth_all, stats, ego velocity). Resumable: a segment whose <stem>.ann.npz exists is skipped (the npz is
written last, atomically). Logs one `[i/N] <segment> ok ...` line per segment.
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt_hr_images as HRI  # noqa: E402

BUCKET = "gs://waymo_open_dataset_v_2_0_1"
TOKEN = "work/.gcs_token"
TYPE2CLS = {1: 1, 2: 3, 3: 5, 4: 4}       # vehicle->car, pedestrian->pedestrian, sign->sign, cyclist->bicycle (world.py 7-class set)
SC = 0.2
HR_PACK = os.environ.get("HR_PACK", "1") == "1"
HR_CAMS = tuple(int(c) for c in os.environ.get("HR_CAMS", "1").split(","))
W_IN, H_IN = 384, 224
FPS = 10
CAMS = (1, 2, 3, 4, 5)                    # FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_LEFT, SIDE_RIGHT
NKP = 15                                  # human keypoints, canonical slots (layout "canon15", see WAYMO_KP)
# Waymo KeypointType -> slot: 0 nose | 1-6 left shoulder, elbow, wrist, hip, knee, ankle | 7-12 right (same order) | 13 forehead | 14 head centre.
# (Packs made before 24/11 used slot = type - 1, which kept only types 1..15 and dropped the right hip/knee/ankle, forehead and head; gt_data7 remaps those.)
WAYMO_KP = {1: 0, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5, 10: 6, 13: 7, 14: 8, 15: 9, 16: 10, 17: 11, 18: 12, 19: 13, 20: 14}
OBJX_COLS = ["frame", "tid", "wtype", "cls", "x_v", "y_v", "z_v", "L", "W", "H", "heading", "vx_w", "vy_w", "vz_w", "ax_w", "ay_w", "az_w",
             "n_pts", "n_top_pts", "diff_det", "diff_trk", "best_cam", "hd_rate_w", "in_corr", "vx_rel", "vy_rel", "vz_rel", "cam_depth", "cam_lat",
             "vis_front", "sync_x", "sync_y", "sync_z", "sync_heading", "sync_L", "sync_W", "sync_H"]
COMPS = ["camera_image", "camera_calibration", "vehicle_pose", "lidar_box", "projected_lidar_box", "camera_box", "camera_to_lidar_box_association",
         "lidar_camera_synced_box", "camera_hkp", "lidar_hkp", "camera_segmentation", "lidar_segmentation", "stats", "lidar", "lidar_calibration"]
W2C = np.full(32, 255, np.uint8)          # Waymo camera-segmentation class -> Cityscapes train id (world.py N_SEG = 19); cone / thin classes -> 255 here
for _k, _v in {2: 13, 3: 14, 4: 15, 5: 14, 6: 18, 7: 17, 8: 14, 9: 11, 10: 12, 11: 12, 15: 5, 17: 7, 18: 6, 19: 2, 20: 0, 21: 0, 22: 0, 23: 1, 24: 8,
               25: 10, 26: 9}.items():
    W2C[_k] = _v
CELL4 = ((np.arange(H_IN) // 4)[:, None] * 96 + (np.arange(W_IN) // 4)[None, :]) * 32


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gcs_cp(src, dst, tries=4):
    """JSON-API download with the shared token file (no gcloud process per file)."""
    import urllib.parse
    import urllib.request
    b, _, o = src[5:].partition("/")
    url = f"https://storage.googleapis.com/storage/v1/b/{b}/o/{urllib.parse.quote(o, safe='')}?alt=media"
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + open(TOKEN).read().strip()})
            with urllib.request.urlopen(req, timeout=180) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            os.replace(dst + ".part", dst)
            return True
        except Exception as e:  # noqa: BLE001
            if "404" in str(e):
                return False
            time.sleep(2 + 4 * i)
    return False


def gcs_ls(prefix):
    import subprocess
    r = subprocess.run(["gcloud", "storage", f"--access-token-file={TOKEN}", "ls", prefix], capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip().endswith(".parquet")]


def nf(x):
    return np.nan if x is None else float(x)


def vec4(x):
    return np.array(x, np.float64).reshape(4, 4)


def ego_polyline(P, t, kmax=30):
    Ti = np.linalg.inv(P[t])
    pts = [(Ti @ np.append(P[min(t + k, len(P) - 1)][:3, 3], 1))[:2] for k in range(kmax + 1)]
    out = [np.array([x, 0.0]) for x in np.arange(0, 5.01, 0.4)]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(b - a)) / 0.4))
        out += [a + (b - a) * s / n for s in range(n)]
    out.append(pts[-1])
    return np.array(out)


class Cam:
    """per-camera canvas geometry: native HxW -> x0.2 -> 384 x h_r -> 224x384 canvas (crop rows row0..row0+224, or replicate-pad when row0 < 0)."""

    def __init__(self, r):
        g = lambda k: float(r[f"[CameraCalibrationComponent].{k}"])  # noqa: E731
        self.H, self.W = int(r["[CameraCalibrationComponent].height"]), int(r["[CameraCalibrationComponent].width"])
        self.h_r = int(round(self.H * SC))
        self.row0 = (self.h_r - H_IN) // 2 if self.h_r >= H_IN else -((H_IN - self.h_r) // 2)
        self.ext = vec4(r["[CameraCalibrationComponent].extrinsic.transform"])
        self.fu, self.fv, self.cu, self.cv = g("intrinsic.f_u"), g("intrinsic.f_v"), g("intrinsic.c_u"), g("intrinsic.c_v")
        self.dist = np.array([g("intrinsic.k1"), g("intrinsic.k2"), g("intrinsic.p1"), g("intrinsic.p2"), g("intrinsic.k3")], np.float32)
        self.K = np.array([self.fu * SC, self.fv * SC, self.cu * SC, self.cv * SC - self.row0], np.float32)
        self.inv = np.linalg.inv(self.ext)

    def canvas(self, a, fill=None):
        """a: [h_r, 384, ...] -> [224, 384, ...]"""
        if self.row0 >= 0:
            return a[self.row0:self.row0 + H_IN]
        p, q = -self.row0, H_IN - self.h_r + self.row0                  # rows padded above / below
        if fill is None:
            return np.concatenate([np.repeat(a[:1], p, 0), a, np.repeat(a[-1:], q, 0)], 0)
        o = np.full((H_IN,) + a.shape[1:], fill, a.dtype)
        o[p:p + self.h_r] = a
        return o

    def box_norm(self, cx, cy, sx, sy):
        """native-pixel centre/size -> normalised (0..1 of the 224x384 canvas), UNclipped, + visible fraction inside the canvas"""
        x1, x2 = (cx - sx / 2) * SC, (cx + sx / 2) * SC
        y1, y2 = (cy - sy / 2) * SC - self.row0, (cy + sy / 2) * SC - self.row0
        a0 = (x2 - x1) * (y2 - y1) + 1e-6
        vis = (np.clip(x2, 0, W_IN) - np.clip(x1, 0, W_IN)).clip(0) * (np.clip(y2, 0, H_IN) - np.clip(y1, 0, H_IN)).clip(0) / a0
        return x1 / W_IN, y1 / H_IN, x2 / W_IN, y2 / H_IN, vis

    def project(self, pv):
        """vehicle-frame points [4,n] -> (u, v canvas px, depth, valid)"""
        pc = self.inv @ pv
        x = pc[0]
        ok = x > 1.0
        xs = np.where(ok, x, 1.0)
        u = self.K[2] - self.K[0] * pc[1] / xs
        v = self.K[3] - self.K[1] * pc[2] / xs
        return u, v, x, ok & (u >= 0) & (u < W_IN) & (v >= 0) & (v < H_IN)


def _rd(path, **kw):
    import pyarrow.parquet as pq
    return pq.read_table(path, **kw).to_pandas()


def lidar_pass(lidar_pq, lcal_pq, lseg_pq, tsu, cams):
    """one pass over the lidar range images: depth (front, compat) / depth_all (5 cams) [N,*,28,48] f16 + projected lidar segmentation.
    Geometry as gt_pack_waymo.lidar_depth (sensor extrinsic only, no per-pixel pose; document: moving-ego rolling distortion up to ~1 m at the sweep seam)."""
    import pyarrow.parquet as pq
    cal = pq.read_table(lcal_pq).to_pandas()
    info = {}
    for _, r in cal.iterrows():
        ln = int(r["key.laser_name"])
        e = vec4(r["[LiDARCalibrationComponent].extrinsic.transform"])
        v_ = r["[LiDARCalibrationComponent].beam_inclination.values"]
        inc = np.array(v_, np.float64) if (v_ is not None and np.size(v_) > 0) else (float(r["[LiDARCalibrationComponent].beam_inclination.min"]),
                                                                                     float(r["[LiDARCalibrationComponent].beam_inclination.max"]))
        info[ln] = (e, inc)
    N = len(tsu)
    tidx = {int(t): i for i, t in enumerate(tsu)}
    depth_all = np.full((N, 5, 28, 48), np.inf, np.float32)
    depth_f = np.full((N, 28, 48), np.inf, np.float32)
    lab = {}                                                                  # frame -> [64,2650,2] int32 (instance, class) of the TOP lidar
    if lseg_pq is not None:
        for _, r in _rd(lseg_pq, filters=[("key.laser_name", "=", 1)]).iterrows():
            fi = tidx.get(int(r["key.frame_timestamp_micros"]))
            if fi is not None:
                shp = [int(x) for x in r["[LiDARSegmentationLabelComponent].range_image_return1.shape"]]
                lab[fi] = np.array(r["[LiDARSegmentationLabelComponent].range_image_return1.values"], np.int32).reshape(shp)
    lf = sorted(lab)
    lseg = np.full((len(lf), 5, 112, 192), 255, np.uint8)
    lrow = {f: i for i, f in enumerate(lf)}
    pf = pq.ParquetFile(lidar_pq)
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g).to_pandas()
        for _, r in df.iterrows():
            fi = tidx.get(int(r["key.frame_timestamp_micros"]))
            ln = int(r["key.laser_name"])
            if fi is None or ln not in info:
                continue
            e, inc = info[ln]
            shp = [int(x) for x in r["[LiDARComponent].range_image_return1.shape"]]
            ri = np.array(r["[LiDARComponent].range_image_return1.values"], np.float32).reshape(shp)
            Hh, Ww = shp[0], shp[1]
            rng = ri[..., 0]
            if isinstance(inc, tuple):
                incl = (1.0 - (np.arange(Hh) + 0.5) / Hh) * (inc[1] - inc[0]) + inc[0]
            else:
                incl = inc[::-1] if inc[0] < inc[-1] else inc
            az = (1.0 - 2.0 * (np.arange(Ww) + 0.5) / Ww) * np.pi - np.arctan2(e[1, 0], e[0, 0])
            AZ, INC = np.meshgrid(az, incl)
            ok = rng > 0
            r_, a_, i_ = rng[ok], AZ[ok], INC[ok]
            pv = e @ np.stack([r_ * np.cos(i_) * np.cos(a_), r_ * np.cos(i_) * np.sin(a_), r_ * np.sin(i_), np.ones_like(r_)], 0)
            cls = lab[fi][..., 1][ok] if (ln == 1 and fi in lab and lab[fi].shape[:2] == rng.shape) else None
            for ci, cam in enumerate(cams):
                u, v, x, vd = cam.project(pv)
                if not vd.any():
                    continue
                gi, gj = (v[vd] // 8).astype(int), (u[vd] // 8).astype(int)
                np.minimum.at(depth_all[fi, ci], (gi, gj), x[vd].astype(np.float32))
                if ci == 0 and ln in (1, 2):
                    np.minimum.at(depth_f[fi], (gi, gj), x[vd].astype(np.float32))
                if cls is not None:
                    o = np.argsort(-x[vd], kind="stable")                    # far first, so the nearest point wins the cell
                    uu, vv = (u[vd][o] // 2).astype(int), (v[vd][o] // 2).astype(int)
                    lseg[lrow[fi], ci, vv, uu] = np.clip(cls[vd][o], 0, 254).astype(np.uint8)
    depth_all[~np.isfinite(depth_all)] = np.nan
    depth_f[~np.isfinite(depth_f)] = np.nan
    return depth_all.astype(np.float16), depth_f.astype(np.float16), np.array(lf, np.int32), lseg


def pack_segment(seg, split, out_dir, tmp_root="work/wtmp_full"):
    out_dir = Path(out_dir)
    stem = seg
    if (out_dir / f"{stem}.ann.npz").exists():
        return seg, "skip"
    tmp = Path(tmp_root) / f"{split}_{seg}"
    tmp.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    try:
        def dl(c):
            return c, gcs_cp(f"{BUCKET}/{split}/{c}/{seg}.parquet", str(tmp / f"{c}.parquet"))
        with ThreadPoolExecutor(6) as ex:
            got = dict(ex.map(dl, COMPS))
        for c in ("camera_image", "camera_calibration", "vehicle_pose", "lidar_box", "projected_lidar_box", "lidar", "lidar_calibration"):
            if not got.get(c):
                return seg, f"download failed: {c}"
        t_dl = time.time() - t_start
        cal = _rd(tmp / "camera_calibration.parquet")
        cams = [Cam(cal[cal["key.camera_name"] == c].iloc[0]) for c in CAMS]
        ext, K = cams[0].ext, cams[0].K
        vp = _rd(tmp / "vehicle_pose.parquet").sort_values("key.frame_timestamp_micros")
        tsu = vp["key.frame_timestamp_micros"].values
        P = np.stack([vec4(x) for x in vp["[VehiclePoseComponent].world_from_vehicle.transform"]])
        N = len(P)
        tsec = (tsu - tsu[0]) / 1e6
        fidx = lambda t: np.searchsorted(tsu, t)  # noqa: E731
        # ---------------------------------------------------------------- images (5 cameras) + ego velocity
        im = _rd(tmp / "camera_image.parquet", columns=["key.frame_timestamp_micros", "key.camera_name", "[CameraImageComponent].image",
                                                         "[CameraImageComponent].velocity.linear_velocity.x", "[CameraImageComponent].velocity.linear_velocity.y",
                                                         "[CameraImageComponent].velocity.linear_velocity.z", "[CameraImageComponent].velocity.angular_velocity.x",
                                                         "[CameraImageComponent].velocity.angular_velocity.y", "[CameraImageComponent].velocity.angular_velocity.z"])
        out_dir.mkdir(parents=True, exist_ok=True)
        offs = {}
        hr = {}                                                              # HR_PACK: 448x768 sidecars (gt_hr_images.py); HR_CAMS default FRONT only
        ego_vel = np.full((N, 6), np.nan, np.float32)
        for ci, c in enumerate(CAMS):
            d = im[im["key.camera_name"] == c].set_index("key.frame_timestamp_micros")
            buf, off = [], [0]
            if HR_PACK and c in HR_CAMS:
                hr[c] = [HRI.enc(HRI.waymo_hr(d.at[t, "[CameraImageComponent].image"], cams[ci].row0)) for t in tsu]
            for t in tsu:
                a = cv2.imdecode(np.frombuffer(d.at[t, "[CameraImageComponent].image"], np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
                a = cv2.resize(a, (W_IN, cams[ci].h_r), interpolation=cv2.INTER_AREA)
                b = cv2.imencode(".jpg", cams[ci].canvas(a), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                buf.append(b)
                off.append(off[-1] + len(b))
            offs[c] = np.array(off, np.int64)
            fn = out_dir / (f"{stem}.jpg" if c == 1 else f"{stem}.c{c}.jpg")
            with open(str(fn) + ".part", "wb") as f:
                f.write(b"".join(buf))
            os.replace(str(fn) + ".part", fn)
            if c == 1:
                for k, col in enumerate(["linear_velocity.x", "linear_velocity.y", "linear_velocity.z", "angular_velocity.x", "angular_velocity.y", "angular_velocity.z"]):
                    ego_vel[:, k] = d.loc[tsu, f"[CameraImageComponent].velocity.{col}"].values
        del im
        if hr:
            HRI.write_hr(out_dir, stem, hr)                                  # sidecar + marker; before .ann.npz so a shard never lacks HR when it appears
        # ---------------------------------------------------------------- ego
        pos = P[:, :3, 3]
        vel = np.gradient(pos, tsec, axis=0)
        speed = np.hypot(vel[:, 0], vel[:, 1]).astype(np.float32)
        yaw = np.arctan2(P[:, 1, 0], P[:, 0, 0])
        R = ext[:3, :3]
        d_ = R.T @ np.array([1.0, 0, 0])
        hz = (K[3] - K[1] * d_[2] / d_[0]) / H_IN
        up = R.T @ np.array([0, 0, 1.0])
        roll = float(np.arctan2(up[1], up[2]))
        # ---------------------------------------------------------------- objects
        lb = _rd(tmp / "lidar_box.parquet")
        pl = _rd(tmp / "projected_lidar_box.parquet")
        lids = {k: i for i, k in enumerate(sorted(set(lb["key.laser_object_id"])))}      # one tid space for every table of this segment
        lb["_fi"] = fidx(lb["key.frame_timestamp_micros"].values)
        lb = lb[(lb["_fi"] < N)].copy()
        lb = lb[tsu[lb["_fi"].values] == lb["key.frame_timestamp_micros"].values].sort_values(["_fi", "key.laser_object_id"]).reset_index(drop=True)
        fi = lb["_fi"].values
        g = lambda k: lb[f"[LiDARBoxComponent].{k}"].values.astype(np.float64)  # noqa: E731
        tid = np.array([lids[k] for k in lb["key.laser_object_id"]], np.float64)
        wtype = lb["[LiDARBoxComponent].type"].values.astype(np.float64)
        pv = np.stack([g("box.center.x"), g("box.center.y"), g("box.center.z"), np.ones(len(lb))], -1)
        pc = (cams[0].inv @ pv.T).T
        ow = np.stack([g("speed.x"), g("speed.y"), g("speed.z")], -1)
        acw = np.stack([g("acceleration.x"), g("acceleration.y"), g("acceleration.z")], -1)
        rel_w = ow - vel[fi]
        rel_v = np.einsum("nji,nj->ni", P[fi][:, :3, :3], rel_w)
        # heading rate in the world frame (finite difference along each track)
        hw = g("box.heading") + yaw[fi]
        hr = np.full(len(lb), np.nan)
        for k in np.unique(tid):
            ix = np.where(tid == k)[0]
            if len(ix) >= 3:
                hr[ix] = np.gradient(np.unwrap(hw[ix]), tsec[fi[ix]])
        # front projected box (for vis_front and the compat filter)
        plf = pl[pl["key.camera_name"] == 1].copy()
        plf["_fi"] = fidx(plf["key.frame_timestamp_micros"].values)
        keyf = {(int(a), k): i for i, (a, k) in enumerate(zip(plf["_fi"].values, plf["key.laser_object_id"].values))}
        pj = lambda k: plf[f"[ProjectedLiDARBoxComponent].{k}"].values.astype(np.float64)  # noqa: E731
        bx = cams[0].box_norm(pj("box.center.x"), pj("box.center.y"), pj("box.size.x"), pj("box.size.y"))
        sel = np.array([keyf.get((int(a), k), -1) for a, k in zip(fi, lb["key.laser_object_id"].values)])
        vis_front = np.where(sel >= 0, bx[4][np.maximum(sel, 0)], 0.0)
        sy = _rd(tmp / "lidar_camera_synced_box.parquet") if got.get("lidar_camera_synced_box") else None
        sync = np.full((len(lb), 8), np.nan)
        if sy is not None and len(sy):
            sy["_fi"] = fidx(sy["key.frame_timestamp_micros"].values)
            key2 = {(int(a), k): i for i, (a, k) in enumerate(zip(sy["_fi"].values, sy["key.laser_object_id"].values))}
            ss = np.array([key2.get((int(a), k), -1) for a, k in zip(fi, lb["key.laser_object_id"].values)])
            q = "[LiDARCameraSyncedBoxComponent]."
            cols = ["most_visible_camera_name"] + [f"camera_synced_box.{k}" for k in ("center.x", "center.y", "center.z", "heading", "size.x", "size.y", "size.z")]
            vals = np.stack([sy[q + c].values.astype(np.float64) for c in cols], -1)
            m_ = ss >= 0
            sync[m_] = vals[ss[m_]]
        objx = np.full((len(lb), len(OBJX_COLS)), np.nan, np.float32)
        objx[:, 0], objx[:, 1], objx[:, 2] = fi, tid, wtype
        objx[:, 3] = [TYPE2CLS.get(int(t), -1) for t in wtype]
        objx[:, 4:7] = pv[:, :3]
        objx[:, 7:10] = np.stack([g("box.size.x"), g("box.size.y"), g("box.size.z")], -1)
        objx[:, 10] = g("box.heading")
        objx[:, 11:14], objx[:, 14:17] = ow, acw
        objx[:, 17], objx[:, 18] = g("num_lidar_points_in_box"), g("num_top_lidar_points_in_box")
        objx[:, 19], objx[:, 20] = g("difficulty_level.detection"), g("difficulty_level.tracking")
        objx[:, 21] = np.where(np.isfinite(sync[:, 0]), sync[:, 0], -1)
        objx[:, 22] = hr
        objx[:, 23] = -1
        objx[:, 24], objx[:, 25], objx[:, 26] = rel_v[:, 0], -rel_v[:, 1], rel_v[:, 2]
        objx[:, 27], objx[:, 28] = pc[:, 0], -pc[:, 1]
        objx[:, 29] = vis_front
        objx[:, 30:34] = sync[:, 1:5]
        objx[:, 34:37] = sync[:, 5:8]
        for t in np.unique(fi):                       # in-corridor: centre within 1.5 m of the ego path of the next 3 s (needs >= 10 future frames)
            if t + 10 >= N:
                continue
            poly = ego_polyline(P, int(t), min(30, N - 1 - int(t)))
            s_ = np.where(fi == t)[0]
            q = pv[s_][:, :2]
            dmin = np.sqrt(((q[:, None, :] - poly[None]) ** 2).sum(-1)).min(1)
            objx[s_, 23] = ((dmin < 1.5) & (q[:, 0] > 0)).astype(np.float32)
        # compat `obj` [R,22]: same filter and meaning as gt_pack_waymo.py
        keep = np.isin(wtype, list(TYPE2CLS)) & (objx[:, 17] >= 3) & (sel >= 0)
        x1, y1, x2, y2 = (np.clip(bx[i][np.maximum(sel, 0)], 0, 1) for i in range(4))
        cwid, chei = (x2 - x1) * W_IN, (y2 - y1) * H_IN
        keep &= (bx[4][np.maximum(sel, 0)] > 0.3) & (cwid > 3) & (chei > 3)
        k = np.where(keep)[0]
        obj = np.zeros((len(k), 22), np.float32)
        obj[:, 0], obj[:, 1], obj[:, 2] = fi[k], tid[k], objx[k, 3]
        obj[:, 3:7] = np.stack([x1[k], y1[k], x2[k], y2[k]], -1)
        obj[:, 7], obj[:, 8], obj[:, 9], obj[:, 10], obj[:, 11] = pc[k, 0], -pc[k, 1], objx[k, 23], 1, pv[k, 2]
        obj[:, 12], obj[:, 13], obj[:, 19] = rel_v[k, 0], -rel_v[k, 1], rel_v[k, 2]
        obj[:, 14:17] = objx[k, 7:10]
        obj[:, 17], obj[:, 18] = objx[k, 10], np.hypot(ow[k, 0], ow[k, 1])
        obj[:, 20], obj[:, 21] = pv[k, 0], pv[k, 1]
        obj_off = np.searchsorted(obj[:, 0], np.arange(N + 1)).astype(np.int64)
        objx_off = np.searchsorted(objx[:, 0], np.arange(N + 1)).astype(np.int64)
        # every projected box on every camera
        pl["_fi"] = fidx(pl["key.frame_timestamp_micros"].values)
        pl = pl[(pl["_fi"] < N)]
        pcam = pl["key.camera_name"].values
        b2 = np.full((len(pl), 9), np.nan, np.float32)
        for ci, c in enumerate(CAMS):
            m_ = pcam == c
            if not m_.any():
                continue
            s_ = pl[m_]
            n_ = cams[ci].box_norm(*(s_[f"[ProjectedLiDARBoxComponent].box.{a}"].values.astype(np.float64) for a in ("center.x", "center.y", "size.x", "size.y")))
            b2[m_] = np.stack([s_["_fi"].values, [lids.get(x, -1) for x in s_["key.laser_object_id"]], np.full(len(s_), c), *n_,
                               s_["[ProjectedLiDARBoxComponent].type"].values], -1)
        b2 = b2[np.lexsort((b2[:, 2], b2[:, 0]))]            # columns: frame, tid, cam, x1, y1, x2, y2, vis, wtype
        # human camera boxes (+ association to lidar tracks)
        cbox = np.zeros((0, 13), np.float32)
        cb_ids = {}
        if got.get("camera_box"):
            cb = _rd(tmp / "camera_box.parquet")
            asc = {}
            if got.get("camera_to_lidar_box_association"):
                a_ = _rd(tmp / "camera_to_lidar_box_association.parquet")
                asc = {k_: lids.get(v_, -1) for k_, v_ in zip(a_["key.camera_object_id"], a_["key.laser_object_id"])}
            cb["_fi"] = fidx(cb["key.frame_timestamp_micros"].values)
            cb = cb[cb["_fi"] < N]
            cb_ids = {k_: i for i, k_ in enumerate(sorted(set(cb["key.camera_object_id"])))}
            rows = []
            for ci, c in enumerate(CAMS):
                s_ = cb[cb["key.camera_name"] == c]
                if not len(s_):
                    continue
                q = "[CameraBoxComponent]."
                n_ = cams[ci].box_norm(*(s_[q + f"box.{a}"].values.astype(np.float64) for a in ("center.x", "center.y", "size.x", "size.y")))
                rows.append(np.stack([s_["_fi"].values, np.full(len(s_), c), [cb_ids[x] for x in s_["key.camera_object_id"]], [asc.get(x, -1) for x in s_["key.camera_object_id"]],
                                      s_[q + "type"].values, *n_, s_[q + "difficulty_level.detection"].values, s_[q + "difficulty_level.tracking"].values], -1))
            if rows:
                cbox = np.concatenate(rows).astype(np.float32)
                cbox = cbox[np.lexsort((cbox[:, 1], cbox[:, 0]))]
        # ---------------------------------------------------------------- keypoints
        kc_meta, kc = np.zeros((0, 4), np.int32), np.zeros((0, NKP, 7), np.float32)
        if got.get("camera_hkp"):
            h = _rd(tmp / "camera_hkp.parquet")
            q = "[CameraHumanKeypointsComponent].camera_keypoints[*]."
            if len(h):
                h["_fi"] = fidx(h["key.frame_timestamp_micros"].values)
                asc2 = {}
                if got.get("camera_to_lidar_box_association"):
                    a_ = _rd(tmp / "camera_to_lidar_box_association.parquet")
                    asc2 = {k_: lids.get(v_, -1) for k_, v_ in zip(a_["key.camera_object_id"], a_["key.laser_object_id"])}
                ids2 = dict(cb_ids)
                kc_meta = np.zeros((len(h), 4), np.int32)
                kc = np.full((len(h), NKP, 7), np.nan, np.float32)
                for i, (_, r) in enumerate(h.iterrows()):
                    cid = r["key.camera_object_id"]
                    ci = CAMS.index(int(r["key.camera_name"]))
                    kc_meta[i] = (r["_fi"], int(r["key.camera_name"]), ids2.setdefault(cid, len(ids2)), asc2.get(cid, -1))
                    for j, ty in enumerate(r[q + "type"]):
                        s = WAYMO_KP.get(int(ty), -1)
                        if not 0 <= s < NKP:
                            continue
                        g3 = lambda k: (r[q + k][j] if r[q + k] is not None else None)  # noqa: E731
                        kc[i, s] = [nf(g3("keypoint_2d.location_px.x")) * SC / W_IN, (nf(g3("keypoint_2d.location_px.y")) * SC - cams[ci].row0) / H_IN,
                                    nf(g3("keypoint_2d.visibility.is_occluded")), nf(g3("keypoint_3d.location_m.x")), nf(g3("keypoint_3d.location_m.y")),
                                    nf(g3("keypoint_3d.location_m.z")), nf(g3("keypoint_3d.visibility.is_occluded"))]
        kl_meta, kl = np.zeros((0, 2), np.int32), np.zeros((0, NKP, 4), np.float32)
        if got.get("lidar_hkp"):
            h = _rd(tmp / "lidar_hkp.parquet")
            q = "[LiDARHumanKeypointsComponent].lidar_keypoints[*]."
            if len(h):
                h["_fi"] = fidx(h["key.frame_timestamp_micros"].values)
                kl_meta = np.zeros((len(h), 2), np.int32)
                kl = np.full((len(h), NKP, 4), np.nan, np.float32)
                for i, (_, r) in enumerate(h.iterrows()):
                    kl_meta[i] = (r["_fi"], lids.get(r["key.laser_object_id"], -1))
                    for j, ty in enumerate(r[q + "type"]):
                        s = WAYMO_KP.get(int(ty), -1)
                        if 0 <= s < NKP:
                            g3 = lambda k: (r[q + k][j] if r[q + k] is not None else None)  # noqa: E731
                            kl[i, s] = [nf(g3("keypoint_3d.location_m.x")), nf(g3("keypoint_3d.location_m.y")), nf(g3("keypoint_3d.location_m.z")),
                                        nf(g3("keypoint_3d.visibility.is_occluded"))]
        # ---------------------------------------------------------------- camera segmentation (panoptic) -> canvas arrays + compat 56x96 `seg`
        cs_idx = np.zeros((0, 2), np.int32)
        cs_sem = np.zeros((0, H_IN, W_IN), np.uint8)
        cs_inst = np.zeros((0, H_IN, W_IN), np.uint16)
        seg56, seg_ok = np.full((N, 56, 96), 255, np.uint8), np.zeros(N, bool)
        cs_div = 1000
        if got.get("camera_segmentation"):
            d = _rd(tmp / "camera_segmentation.parquet")
            if len(d):
                d["_fi"] = fidx(d["key.frame_timestamp_micros"].values)
                d = d[d["_fi"] < N].sort_values(["_fi", "key.camera_name"])
                idx, sem_l, inst_l = [], [], []
                for _, r in d.iterrows():
                    ci = CAMS.index(int(r["key.camera_name"]))
                    div = int(r["[CameraSegmentationLabelComponent].panoptic_label_divisor"])
                    cs_div = div
                    p = cv2.imdecode(np.frombuffer(r["[CameraSegmentationLabelComponent].panoptic_label"], np.uint8), cv2.IMREAD_UNCHANGED)
                    if p.ndim == 3:
                        p = p[..., 0]
                    p = cv2.resize(p.astype(np.uint16), (W_IN, cams[ci].h_r), interpolation=cv2.INTER_NEAREST)
                    sem = cams[ci].canvas((p // div).astype(np.uint8), fill=255)
                    inst = cams[ci].canvas((p % div).astype(np.uint16), fill=0)
                    idx.append((int(r["_fi"]), int(r["key.camera_name"])))
                    sem_l.append(sem)
                    inst_l.append(inst)
                    if ci == 0:
                        cnt = np.bincount((CELL4 + np.minimum(sem, 31)).ravel(), minlength=56 * 96 * 32).reshape(56 * 96, 32)
                        seg56[int(r["_fi"])] = W2C[cnt.argmax(1)].reshape(56, 96)
                        seg_ok[int(r["_fi"])] = True
                if idx:
                    cs_idx, cs_sem, cs_inst = np.array(idx, np.int32), np.stack(sem_l), np.stack(inst_l)
        # ---------------------------------------------------------------- lidar: depth (compat + all cameras) and projected lidar segmentation
        depth_all, depth_f, ls_frames, ls_cls = lidar_pass(str(tmp / "lidar.parquet"), str(tmp / "lidar_calibration.parquet"),
                                                          str(tmp / "lidar_segmentation.parquet") if got.get("lidar_segmentation") else None, tsu, cams)
        # ---------------------------------------------------------------- stats
        st = _rd(tmp / "stats.parquet").sort_values("key.frame_timestamp_micros") if got.get("stats") else None
        stats_cnt = np.zeros((N, 2, 5), np.int32)
        sinfo = {}
        if st is not None and len(st):
            sinfo = dict(time_of_day=str(st["[StatsComponent].time_of_day"].iloc[0]), location=str(st["[StatsComponent].location"].iloc[0]),
                         weather=str(st["[StatsComponent].weather"].iloc[0]))
            for _, r in st.iterrows():
                f_ = int(fidx(int(r["key.frame_timestamp_micros"])))
                if f_ >= N:
                    continue
                for j, kk in enumerate(("lidar", "camera")):
                    for ty, cn in zip(r[f"[StatsComponent].{kk}_object_counts.types"], r[f"[StatsComponent].{kk}_object_counts.counts"]):
                        if 0 <= int(ty) < 5:
                            stats_cnt[f_, j, int(ty)] = cn
        meta = dict(source="waymo_v2.0.1", split=split, segment=seg, fps=FPS, n=N, n_obj=int(len(obj)), n_objx=int(len(objx)), roll_deg=round(float(np.degrees(roll)), 2),
                    format="full1", cams=list(CAMS), cam_names=["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"], objx_cols=OBJX_COLS,
                    cseg_divisor=cs_div, stats=sinfo, n_cseg=int(len(cs_idx)), n_lseg=int(len(ls_frames)), n_kp_cam=int(len(kc)), n_kp_lidar=int(len(kl)),
                    seconds=round(time.time() - t_start, 1), dl_seconds=round(t_dl, 1))
        arrs = dict(jpg_off=offs[1], pose=P, ext=ext, K=K, speed=speed, ts=tsec.astype(np.float32), horizon=np.full(N, hz, np.float32), roll=np.full(N, roll, np.float32),
                    obj=obj, obj_off=obj_off, depth=depth_f, seg=seg56, seg_ok=seg_ok, meta=json.dumps(meta),
                    cam_ext=np.stack([c.ext for c in cams]), cam_K=np.stack([c.K for c in cams]), cam_dist=np.stack([c.dist for c in cams]),
                    cam_row0=np.array([c.row0 for c in cams], np.int32), ego_vel=ego_vel, yaw=yaw.astype(np.float32),
                    objx=objx, objx_off=objx_off, box2d=b2, cbox=cbox, kp_cam_meta=kc_meta, kp_cam=kc, kp_layout=np.array("canon15"), kp_lidar_meta=kl_meta, kp_lidar=kl,
                    cseg_idx=cs_idx, cseg_sem=cs_sem, cseg_inst=cs_inst, depth_all=depth_all, lseg_frames=ls_frames, lseg_cls=ls_cls, stats_cnt=stats_cnt)
        for c in CAMS[1:]:
            arrs[f"c{c}_jpg_off"] = offs[c]
        np.savez_compressed(out_dir / f"{stem}.tmp.npz", **arrs)
        os.replace(out_dir / f"{stem}.tmp.npz", out_dir / f"{stem}.ann.npz")
        return seg, (f"ok N={N} obj={len(obj)} objx={len(objx)} b2={len(b2)} cbox={len(cbox)} kp={len(kc)}/{len(kl)} cseg={len(cs_idx)} lseg={len(ls_frames)} "
                     f"{time.time() - t_start:.0f}s (dl {t_dl:.0f}s)")
    except Exception as e:  # noqa: BLE001
        import traceback
        return seg, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-600:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _job(a):
    return pack_segment(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="0/1", help="i/n: this process takes segments i, i+n, ... of the sorted list")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--one")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-file", default=None)
    a = ap.parse_args()
    if a.one:
        print(pack_segment(a.one, a.split, a.out))
        return
    pi, pn = (int(x) for x in a.part.split("/"))
    names = sorted(os.path.basename(u)[:-8] for u in gcs_ls(f"{BUCKET}/{a.split}/lidar_box/"))
    names = names[pi::pn]
    if a.limit:
        names = names[:a.limit]
    say(f"{a.split}: {len(names)} segments (part {a.part}), {a.workers} workers -> {a.out}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        for i, (seg, msg) in enumerate(pool.imap_unordered(_job, [(n, a.split, a.out) for n in names]), 1):
            say(f"[{i}/{len(names)}] {seg} {msg}")
            if a.stop_file and os.path.exists(a.stop_file):
                pool.terminate()
                break
    say("FULL WAYMO PACK DONE", a.split, a.part)


if __name__ == "__main__":
    main()
