"""Ground-truth packer: Waymo Open Perception v2.0.1 (parquet on GCS) -> shards for the world model (NO teacher models).

  python gt_pack_waymo.py --out $D/world_gt/shards --val-out $D/world_gt/val_shards --n-train 150 --n-val 20 [--workers 4]
  python gt_pack_waymo.py --one <segment> --split training --out DIR          (single segment, used by the selftest)

One segment = FRONT camera, 10 Hz, ~200 frames. Streams component parquets (camera_image, lidar_box, projected_lidar_box, vehicle_pose,
camera_calibration) with `gcloud storage cp --access-token-file=work/.gcs_token`, packs, deletes the local parquet. Resumable (skips
segments whose .ann.npz exists). Frames: 1920x1280 -> 384x256 (scale 0.2) -> rows 16..240 = 224x384; intrinsics are updated to match.

SHARD (<stem>.jpg = concatenated JPEG frames, <stem>.ann.npz):
  jpg_off [N+1]  pose [N,4,4] f8 (vehicle->world)  ext [4,4] (camera->vehicle, Waymo camera axes x fwd, y left, z up)  K [4] fu,fv,cu,cv in crop px
  speed [N] m/s (ego, from pose)   ts [N] s   horizon [N] (0..1 of height), roll [N] rad (camera mount from calibration)
  obj [R,22] float32 (sorted by frame): 0 frame, 1 tid, 2 cls (7-class set of world.py), 3-6 box x1,y1,x2,y2 (0..1 of the 224x384 crop),
      7 dist (camera depth, m), 8 lat (m, right +), 9 in_corridor (1/0, -1 unknown), 10 conf (1), 11 z (vehicle frame, m), 12 vx_rel (m/s, forward,
      object minus ego), 13 vy_rel (right +), 14 L, 15 W, 16 H (m), 17 heading rel. ego forward (rad), 18 |v| absolute (m/s), 19 vz_rel,
      20 x_v (vehicle frame fwd), 21 y_v (vehicle frame left)
  obj_off [N+1]   meta (json string: source, fps, segment, scene stats)
Labels that Waymo does not give (lights, lanes, segmentation, latent) are simply absent: the dataset masks them.
Object velocity comes from lidar_box speed (global frame, verified against finite differences of the world position).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BUCKET = "gs://waymo_open_dataset_v_2_0_1"
TOKEN = "work/.gcs_token"
TYPE2CLS = {1: 1, 2: 3, 3: 5, 4: 4}      # vehicle->car, pedestrian->pedestrian, sign->sign, cyclist->bicycle
SC = 0.2                                  # 1920x1280 -> 384x256
ROW0, H_IN, W_IN = 16, 224, 384
FPS = 10
DEPTH = False                             # --depth: also pack sparse LiDAR depth


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gcs_cp(src, dst, tries=4):
    for i in range(tries):
        r = subprocess.run(["gcloud", "storage", f"--access-token-file={TOKEN}", "cp", src, dst], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(dst):
            return True
        time.sleep(3 + 5 * i)
    return False


def gcs_ls(prefix):
    r = subprocess.run(["gcloud", "storage", f"--access-token-file={TOKEN}", "ls", prefix], capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip().endswith(".parquet")]


def vec4(x):
    return np.array(x, np.float64).reshape(4, 4)


def ego_polyline(P, t, kmax=30):
    """ego positions t..t+kmax in the vehicle frame at t, densified every ~0.4 m, + 5 m straight ahead. -> [M,2] (x fwd, y left)"""
    Ti = np.linalg.inv(P[t])
    pts = [(Ti @ np.append(P[min(t + k, len(P) - 1)][:3, 3], 1))[:2] for k in range(kmax + 1)]
    out = [np.array([x, 0.0]) for x in np.arange(0, 5.01, 0.4)]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(b - a)) / 0.4))
        out += [a + (b - a) * s / n for s in range(n)]
    out.append(pts[-1])
    return np.array(out)


def pack_segment(seg, split, out_dir, tmp_root="work/wtmp"):
    import pandas as pd
    import pyarrow.parquet as pq
    out_dir = Path(out_dir)
    stem = seg
    if (out_dir / f"{stem}.ann.npz").exists():
        return seg, "skip"
    tmp = Path(tmp_root) / seg
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for c in (("camera_image", "lidar_box", "projected_lidar_box", "vehicle_pose", "camera_calibration")
                  + (("lidar", "lidar_calibration") if DEPTH else ())):
            if not gcs_cp(f"{BUCKET}/{split}/{c}/{seg}.parquet", str(tmp / f"{c}.parquet")):
                return seg, f"download failed: {c}"
        cal = pq.read_table(tmp / "camera_calibration.parquet").to_pandas()
        c = cal[cal["key.camera_name"] == 1].iloc[0]
        fu, fv = float(c["[CameraCalibrationComponent].intrinsic.f_u"]), float(c["[CameraCalibrationComponent].intrinsic.f_v"])
        cu, cv = float(c["[CameraCalibrationComponent].intrinsic.c_u"]), float(c["[CameraCalibrationComponent].intrinsic.c_v"])
        ext = vec4(c["[CameraCalibrationComponent].extrinsic.transform"])
        K = np.array([fu * SC, fv * SC, cu * SC, cv * SC - ROW0], np.float32)
        vp = pq.read_table(tmp / "vehicle_pose.parquet").to_pandas().sort_values("key.frame_timestamp_micros")
        tsu = vp["key.frame_timestamp_micros"].values
        P = np.stack([vec4(x) for x in vp["[VehiclePoseComponent].world_from_vehicle.transform"]])
        N = len(P)
        tsec = (tsu - tsu[0]) / 1e6
        # ---- frames
        im = pq.read_table(tmp / "camera_image.parquet", filters=[("key.camera_name", "=", 1)],
                           columns=["key.frame_timestamp_micros", "[CameraImageComponent].image"]).to_pandas()
        im = im.set_index("key.frame_timestamp_micros")["[CameraImageComponent].image"]
        buf, off = [], [0]
        for t in tsu:
            a = cv2.imdecode(np.frombuffer(im[t], np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            a = cv2.resize(a, (384, 256), interpolation=cv2.INTER_AREA)[ROW0:ROW0 + H_IN]
            b = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            buf.append(b)
            off.append(off[-1] + len(b))
        del im
        # ---- ego motion
        pos = P[:, :3, 3]
        vel = np.gradient(pos, tsec, axis=0)
        speed = np.hypot(vel[:, 0], vel[:, 1]).astype(np.float32)
        # ---- camera geometry from the calibration (mount): horizon = forward-horizontal ray, roll = tilt of the vehicle up vector
        R = ext[:3, :3]
        d = R.T @ np.array([1.0, 0, 0])
        hz = (cv * SC - ROW0 - fv * SC * d[2] / d[0]) / H_IN
        up = R.T @ np.array([0, 0, 1.0])
        roll = float(np.arctan2(up[1], up[2]))
        # ---- objects
        lb = pq.read_table(tmp / "lidar_box.parquet").to_pandas()
        pl = pq.read_table(tmp / "projected_lidar_box.parquet", filters=[("key.camera_name", "=", 1)]).to_pandas()
        m = lb.merge(pl, on=["key.frame_timestamp_micros", "key.laser_object_id"], suffixes=("", "_p"))
        m = m[m["[LiDARBoxComponent].type"].isin(TYPE2CLS.keys())]
        m = m[m["[LiDARBoxComponent].num_lidar_points_in_box"] >= 3]
        fi = np.searchsorted(tsu, m["key.frame_timestamp_micros"].values)
        okf = (fi < N) & (tsu[np.minimum(fi, N - 1)] == m["key.frame_timestamp_micros"].values)
        m, fi = m[okf], fi[okf]
        g = lambda k: m[f"[LiDARBoxComponent].{k}"].values.astype(np.float64)  # noqa: E731
        p = lambda k: m[f"[ProjectedLiDARBoxComponent].{k}"].values.astype(np.float64)  # noqa: E731
        x1, x2 = (p("box.center.x") - p("box.size.x") / 2) * SC, (p("box.center.x") + p("box.size.x") / 2) * SC
        y1, y2 = (p("box.center.y") - p("box.size.y") / 2) * SC - ROW0, (p("box.center.y") + p("box.size.y") / 2) * SC - ROW0
        a0 = (x2 - x1) * (y2 - y1) + 1e-6
        cx1, cx2, cy1, cy2 = np.clip(x1, 0, W_IN), np.clip(x2, 0, W_IN), np.clip(y1, 0, H_IN), np.clip(y2, 0, H_IN)
        vis = (cx2 - cx1).clip(0) * (cy2 - cy1).clip(0) / a0
        keep = (vis > 0.3) & ((cx2 - cx1) > 3) & ((cy2 - cy1) > 3)
        m, fi = m[keep], fi[keep]
        g = lambda k: m[f"[LiDARBoxComponent].{k}"].values.astype(np.float64)  # noqa: E731
        x1, y1, x2, y2 = cx1[keep], cy1[keep], cx2[keep], cy2[keep]
        ids = {k: i for i, k in enumerate(sorted(set(m["key.laser_object_id"])))}
        tid = np.array([ids[k] for k in m["key.laser_object_id"]], np.float64)
        pv = np.stack([g("box.center.x"), g("box.center.y"), g("box.center.z"), np.ones(len(m))], -1)
        pc = (np.linalg.inv(ext) @ pv.T).T
        ow = np.stack([g("speed.x"), g("speed.y"), g("speed.z")], -1)                 # global frame
        rel_w = ow - vel[fi]
        Rt = P[fi][:, :3, :3]
        rel_v = np.einsum("nji,nj->ni", Rt, rel_w)                                    # R^T rel (vehicle frame)
        cls = np.array([TYPE2CLS[int(t)] for t in m["[LiDARBoxComponent].type"].values], np.float64)
        rows = np.zeros((len(m), 22), np.float32)
        rows[:, 0], rows[:, 1], rows[:, 2] = fi, tid, cls
        rows[:, 3:7] = np.stack([x1 / W_IN, y1 / H_IN, x2 / W_IN, y2 / H_IN], -1)
        rows[:, 7], rows[:, 8] = pc[:, 0], -pc[:, 1]
        rows[:, 9], rows[:, 10] = -1, 1
        rows[:, 11] = pv[:, 2]
        rows[:, 12], rows[:, 13], rows[:, 19] = rel_v[:, 0], -rel_v[:, 1], rel_v[:, 2]
        rows[:, 14], rows[:, 15], rows[:, 16] = g("box.size.x"), g("box.size.y"), g("box.size.z")
        rows[:, 17] = g("box.heading")
        rows[:, 18] = np.hypot(ow[:, 0], ow[:, 1])
        rows[:, 20], rows[:, 21] = pv[:, 0], pv[:, 1]
        # in-corridor: object centre within 1.5 m of the ego path of the next 3 s (needs >= 10 future frames)
        for t in np.unique(fi):
            if t + 10 >= N:
                continue
            poly = ego_polyline(P, int(t), min(30, N - 1 - int(t)))
            sel = np.where(fi == t)[0]
            q = rows[sel][:, [20, 21]]
            dmin = np.sqrt(((q[:, None, :] - poly[None]) ** 2).sum(-1)).min(1)
            rows[sel, 9] = ((dmin < 1.5) & (q[:, 0] > 0)).astype(np.float32)
        o = np.argsort(rows[:, 0], kind="stable")
        rows = rows[o]
        obj_off = np.searchsorted(rows[:, 0], np.arange(N + 1)).astype(np.int64)
        extra = {}
        if DEPTH:
            try:
                extra["depth"] = lidar_depth(tmp / "lidar.parquet", tmp / "lidar_calibration.parquet", tsu, ext, K)
            except Exception as e:  # noqa: BLE001
                say(f"depth failed for {seg}: {type(e).__name__}: {e}")     # shard still written without depth (backfill later)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{stem}.jpg.part", "wb") as f:
            f.write(b"".join(buf))
        os.replace(out_dir / f"{stem}.jpg.part", out_dir / f"{stem}.jpg")
        meta = dict(source="waymo_v2.0.1", split=split, segment=seg, fps=FPS, n=N, n_obj=int(len(rows)), roll_deg=round(np.degrees(roll), 2))
        np.savez(out_dir / f"{stem}.tmp.npz", jpg_off=np.array(off, np.int64), pose=P, ext=ext, K=K, speed=speed, ts=tsec.astype(np.float32),
                 horizon=np.full(N, hz, np.float32), roll=np.full(N, roll, np.float32), obj=rows, obj_off=obj_off, meta=json.dumps(meta), **extra)
        os.replace(out_dir / f"{stem}.tmp.npz", out_dir / f"{stem}.ann.npz")
        return seg, f"ok N={N} objs={len(rows)}"
    except Exception as e:  # noqa: BLE001
        import traceback
        return seg, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _col(df, *keys):
    for c in df.columns:
        if all(k in c for k in keys):
            return c
    raise KeyError(keys)


def lidar_depth(lidar_pq, calib_pq, tsu, ext, K, lasers=(1, 2)):
    """Sparse front-camera depth [N,28,48] float16 (NaN = no return), stride 8 of the 224x384 crop, from the v2 `lidar` range images.
    Official recipe (waymo-open-dataset range_image_utils / v2 lidar_utils, numpy port): per cell the beam inclination comes from
    lidar_calibration (TOP: explicit non-uniform beams, ascending, row 0 = highest; others: uniform min..max), azimuth from the column and the
    extrinsic yaw (az = (1 - 2(col+.5)/W)*pi - atan2(e10, e00); the extrinsic then rotates it back), point = sensor -> vehicle extrinsic, then vehicle ->
    camera with the packed `ext` (camera->vehicle) and K; depth = camera forward axis (same quantity as obj dist). Minimum per 8x8 cell."""
    import pyarrow.parquet as pq
    cal = pq.read_table(calib_pq).to_pandas()
    cinfo = {}
    for _, r in cal.iterrows():
        ln = int(r[_col(cal, "laser_name")])
        e = vec4(r[_col(cal, "extrinsic", "transform")])
        inc = None
        try:
            v_ = r[_col(cal, "beam_inclination", "values")]
            inc = np.array(v_, np.float64) if v_ is not None else None
        except KeyError:
            pass
        if inc is None or inc.ndim == 0 or inc.size == 0:
            inc = (float(r[_col(cal, "beam_inclination", "min")]), float(r[_col(cal, "beam_inclination", "max")]))
        cinfo[ln] = (e, inc)
    tb = pq.read_table(lidar_pq, filters=[("key.laser_name", "in", list(lasers))])
    df = tb.to_pandas()
    cv_, cr_ = _col(df, "range_image_return1", "values"), _col(df, "range_image_return1", "shape")
    inv = np.linalg.inv(ext)
    fu, fv, cu, cv = [float(x) for x in K]
    N = len(tsu)
    depth = np.full((N, 28, 48), np.inf, np.float32)
    tidx = {int(t): i for i, t in enumerate(tsu)}
    for _, r in df.iterrows():
        fi = tidx.get(int(r["key.frame_timestamp_micros"]))
        if fi is None:
            continue
        ln = int(r["key.laser_name"])
        e, inc = cinfo[ln]
        shp = [int(x) for x in r[cr_]]
        ri = np.array(r[cv_], np.float32).reshape(shp)
        Hh, Ww = shp[0], shp[1]
        rng = ri[..., 0]
        if isinstance(inc, tuple):
            incl = (1.0 - (np.arange(Hh) + 0.5) / Hh) * (inc[1] - inc[0]) + inc[0]
        else:
            incl = inc[::-1] if inc[0] < inc[-1] else inc
        az = (1.0 - 2.0 * (np.arange(Ww) + 0.5) / Ww) * np.pi - np.arctan2(e[1, 0], e[0, 0])      # official: (ratio*2-1)*pi - az_correction
        AZ, INC = np.meshgrid(az, incl)
        ok = rng > 0
        r_ = rng[ok]
        a_, i_ = AZ[ok], INC[ok]
        pts = np.stack([r_ * np.cos(i_) * np.cos(a_), r_ * np.cos(i_) * np.sin(a_), r_ * np.sin(i_), np.ones_like(r_)], 0)
        pv = e @ pts
        pc = inv @ pv
        x = pc[0]
        m = x > 1.0
        u = cu - fu * pc[1][m] / x[m]
        v = cv - fv * pc[2][m] / x[m]
        gi = np.floor(v / 8).astype(int)
        gj = np.floor(u / 8).astype(int)
        mm = (gi >= 0) & (gi < 28) & (gj >= 0) & (gj < 48)
        np.minimum.at(depth[fi], (gi[mm], gj[mm]), x[m][mm].astype(np.float32))
    depth[~np.isfinite(depth)] = np.nan
    return depth.astype(np.float16)


def backfill_depth(out_dir, seg, split="training", tmp_root="work/wtmp"):
    """add `depth` to an existing shard (reads ext/K/ts from it; downloads only lidar + lidar_calibration)."""
    ann = Path(out_dir) / f"{seg}.ann.npz"
    if not ann.exists():
        return seg, "no shard"
    z = dict(np.load(ann, allow_pickle=False))
    if "depth" in z:
        return seg, "has depth"
    tmp = Path(tmp_root) / ("bf_" + seg)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for c in ("lidar", "lidar_calibration"):
            if not gcs_cp(f"{BUCKET}/{split}/{c}/{seg}.parquet", str(tmp / f"{c}.parquet")):
                return seg, f"download failed: {c}"
        tsu = np.round(z["ts"].astype(np.float64) * 1e6).astype(np.int64)         # placeholder; replaced by exact stamps below
        import pyarrow.parquet as pq
        vp = pq.read_table(tmp / "lidar.parquet", columns=["key.frame_timestamp_micros"]).to_pandas()["key.frame_timestamp_micros"].unique()
        vp = np.sort(vp)
        if len(vp) != len(z["ts"]):
            return seg, f"frame count mismatch lidar={len(vp)} shard={len(z['ts'])}"
        z["depth"] = lidar_depth(tmp / "lidar.parquet", tmp / "lidar_calibration.parquet", vp, z["ext"], z["K"])
        np.savez(Path(out_dir) / f"{seg}.tmp.npz", **z)
        os.replace(Path(out_dir) / f"{seg}.tmp.npz", ann)
        return seg, f"depth ok density={np.isfinite(z['depth']).mean():.3f}"
    except Exception as e:  # noqa: BLE001
        import traceback
        return seg, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _bf2(a):
    return backfill_depth(*a)


def pick(split, n, seed):
    names = sorted(os.path.basename(u)[:-8] for u in gcs_ls(f"{BUCKET}/{split}/lidar_box/"))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    return names[:n]


def _job(a):
    return pack_segment(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--val-out")
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--one")
    ap.add_argument("--split", default="training")
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", action="store_true", help="pack sparse front-camera LiDAR depth (needs lidar + lidar_calibration downloads)")
    ap.add_argument("--backfill-depth", action="store_true", help="add depth to shards already in --out/--val-out")
    a = ap.parse_args()
    global DEPTH
    DEPTH = a.depth
    if a.one:
        print(pack_segment(a.one, a.split, a.out))
        return
    if a.backfill_depth:
        jobs = [(str(a.out), p.name[:-8], "training") for p in sorted(Path(a.out).glob("*.ann.npz"))]
        jobs = [(o, sg, sp) for o, sg, sp in jobs]
        if a.val_out and Path(a.val_out).exists():
            jobs += [(str(a.val_out), p.name[:-8], "validation") for p in sorted(Path(a.val_out).glob("*.ann.npz"))]
        say(f"backfill depth: {len(jobs)} shards, {a.workers} workers")
        with Pool(a.workers) as pool:
            for i, (seg, msg) in enumerate(pool.imap_unordered(_bf2, jobs), 1):
                say(f"[{i}/{len(jobs)}] {seg[:24]} {msg}")
                if a.stop_file and os.path.exists(a.stop_file):
                    pool.terminate()
                    break
        say("BACKFILL DONE")
        return
    tr, va = pick("training", a.n_train, a.seed), pick("validation", a.n_val, a.seed)
    Path(a.val_out).mkdir(parents=True, exist_ok=True)
    (Path(a.val_out) / "val_list.txt").write_text("\n".join(va))
    (Path(a.out).parent / "train_list.txt").write_text("\n".join(tr))
    jobs, vi, ti = [], 0, 0
    while vi < len(va) or ti < len(tr):                                  # interleave: 1 val per 6 train so both fill in step
        for _ in range(6):
            if ti < len(tr):
                jobs.append((tr[ti], "training", a.out)); ti += 1
        if vi < len(va):
            jobs.append((va[vi], "validation", a.val_out)); vi += 1
    say(f"{len(tr)} train + {len(va)} val segments, {a.workers} workers")
    done = 0
    with Pool(a.workers) as pool:
        for seg, msg in pool.imap_unordered(_job, jobs):
            done += 1
            say(f"[{done}/{len(jobs)}] {seg[:24]} {msg}")
            if a.stop_file and os.path.exists(a.stop_file):
                say("STOP file: terminating")
                pool.terminate()
                break
    say("PACK DONE")


if __name__ == "__main__":
    main()
