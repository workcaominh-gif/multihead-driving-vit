"""FULL-superset BDD100K packer (keys documented in docs/full_shard_format.md). Compat part reuses gt_pack_bdd.py code, so every key `gt_data.Seg` reads has the SAME meaning.

  python gt_pack_full_bdd.py --prep                            one-off (any session): selection json per shard -> $D/world_gt/full/_sel/
  python gt_pack_full_bdd.py --run --part 0/4 --workers 3      pack this part's shards (resumable) -> bdd_train/ bdd_val/ (+ logs)
  python gt_pack_full_bdd.py --run --limit 1 --out DIR         test

Items = every labelled photo: the 10k-seg photos (image from the 10k zip) + ALL det-labelled photos of the 100k zip (train 70k, val 10k) not already in that set,
plus every MOT-20 video (5 fps sequence) as a temporal shard. Static shards `bdds_NNNN` / `bdds_vNNNN` hold 300 photos; video shards `bddv_<video>`.
Not available in any archive on Drive: MOT tracking labels (images20-track-* are images only; bdd100k_det_20_labels.zip is images only).
"""
import argparse
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gt_hr_images as HRI  # noqa: E402
import gt_pack_bdd as B  # noqa: E402  (compat helpers: canvas, jpg, small, speed_series, interp, brake_at, DRV_LUT, CLS, LIGHT, boxes_from, lane_mask, zf)

D = B.D
BZ = B.BZ
ROOT = D / "world_gt/full"
SEL = ROOT / "_sel"
H_IN, W_IN, SC, ROW0, PER = B.H_IN, B.W_IN, B.SC, B.ROW0, B.PER
CAT = ["car", "truck", "bus", "train", "person", "bike", "motor", "traffic sign", "traffic light", "rider"]
WEATHER = ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined"]
SCENE = ["city street", "highway", "residential", "parking lot", "gas stations", "tunnel", "undefined"]
TOD = ["daytime", "night", "dawn/dusk", "undefined"]
LANE_T = {"crosswalk": 1, "double other": 2, "double white": 3, "double yellow": 4, "road curb": 5, "single other": 6, "single white": 7, "single yellow": 8}
LANE_D = {"parallel": 1, "vertical": 2}
LANE_S = {"solid": 1, "dashed": 2}
OBJX_COLS = ["frame", "label_id", "cat", "cls", "x1", "y1", "x2", "y2", "vis", "occluded", "truncated", "light"]
IMU_WIN, GPS_WIN = 2.0, 5.0
say = B.say


def tag(lst, v):
    return lst.index(v) if v in lst else -1


def prep():
    SEL.mkdir(parents=True, exist_ok=True)
    z = B.zf(str(BZ / "bdd100k_zenodo.zip"))
    lab = {}
    for sp in ("train", "val"):
        say("labels json", sp)
        for e in json.loads(z.read(f"bdd100k/labels/bdd100k_labels_images_{sp}.json")):
            lab[e["name"][:-4]] = dict(e, _sp=sp)
    seg = {}
    for n in B.zf(str(BZ / "bdd100k_seg_maps.zip")).namelist():
        if n.startswith("labels/") and n.endswith(".png"):
            seg[os.path.basename(n)[:-len("_train_id.png")] if n.endswith("_train_id.png") else os.path.basename(n)[:-4]] = (n.split("/")[1], n)
    drv = {}
    for n in B.zf(str(BZ / "bdd100k_drivable_maps.zip")).namelist():
        if n.startswith("labels/") and n.endswith(".png"):
            drv[os.path.basename(n).replace("_drivable_id", "")[:-4]] = (n.split("/")[1], n)
    z10 = {os.path.basename(n)[:-4]: n for n in B.zf(str(BZ / "bdd100k_images_10k.zip")).namelist() if n.endswith(".jpg")}
    z100 = {os.path.basename(n)[:-4]: n for n in B.zf(str(BZ / "bdd100k_images_100k.zip")).namelist() if n.endswith(".jpg")}
    info = {os.path.basename(n)[:-5]: n for n in B.zf(str(BZ / "bdd100k_info.zip")).namelist() if n.endswith(".json")}
    say("seg", len(seg), "drv", len(drv), "labels", len(lab), "10k", len(z10), "100k", len(z100), "info", len(info))
    items, seen = [], set()
    for nm, (sp, m) in sorted(seg.items()):
        if nm in z10:
            items.append(dict(name=nm, split=sp, img_zip="bdd100k_images_10k.zip", img=z10[nm], seg=m))
            seen.add(nm)
    for sp in ("train", "val"):
        for nm in sorted(k for k, e in lab.items() if e["_sp"] == sp and k in z100 and k not in seen):
            items.append(dict(name=nm, split=sp, img_zip="bdd100k_images_100k.zip", img=z100[nm]))
    for it in items:
        nm = it["name"]
        if nm in drv:
            it["drv"] = drv[nm][1]
        if nm in info:
            it["info"] = info[nm]
        if nm in lab:
            e = lab[nm]
            it["t"] = e.get("timestamp", 10000) / 1000.0
            it["tags"] = [tag(WEATHER, e["attributes"].get("weather")), tag(SCENE, e["attributes"].get("scene")), tag(TOD, e["attributes"].get("timeofday"))]
            it["lab"] = {"labels": [l for l in e["labels"] if l["category"] in B.CLS or l["category"] == "lane"]}
    jobs = []
    for sp in ("train", "val"):
        its = [i for i in items if i["split"] == sp]
        for k in range(0, len(its), PER):
            stem = f"bdds_{'v' if sp == 'val' else ''}{k // PER:04d}"
            json.dump(its[k:k + PER], open(SEL / f"{stem}.json", "w"))
            jobs.append(dict(kind="static", stem=stem, split=sp))
    zi = B.zf(str(BZ / "bdd100k_info.zip"))
    for zname, sp in (("images20-track-train-1", "train"), ("images20-track-train-2", "train"), ("images20-track-train-3", "train"), ("images20-track-val-1", "val")):
        byv = {}
        for n in B.zf(str(BZ / f"{zname}.zip")).namelist():
            if n.endswith(".jpg"):
                byv.setdefault(n.split("/")[-2], []).append(n)
        for v in sorted(byv):
            stem = f"bddv_{v}"
            json.dump(dict(video=v, split=sp, zip=f"{zname}.zip", members=byv[v], info=info.get(v)), open(SEL / f"{stem}.json", "w"))
            jobs.append(dict(kind="video", stem=stem, split=sp))
    json.dump(jobs, open(SEL / "jobs.json", "w"))
    c = lambda k: sum(1 for i in items if i.get(k))  # noqa: E731
    say(f"PREP full: {len(items)} photos (seg {c('seg')} drv {c('drv')} det {c('lab')} info {c('info')} tags {c('tags')}), "
        f"{sum(j['kind'] == 'static' for j in jobs)} static + {sum(j['kind'] == 'video' for j in jobs)} video shards")


def imu_series(info):
    """-> dict of float64 arrays with times in s relative to the video start: acc [n,4] (t,x,y,z), gyr, mag, gps [m,7] (t, lat, lon, speed, course, h_acc, alt)."""
    t0 = info.get("startTime", 0)
    o = {}
    for k, src in (("acc", "accelerometer"), ("gyr", "gyro"), ("mag", "magnetometer")):
        v = info.get(src) or []
        o[k] = np.array([[(r["timestamp"] - t0) / 1000.0, r["x"], r["y"], r["z"]] for r in v if "timestamp" in r], np.float64).reshape(-1, 4)
    loc, gps = info.get("locations") or [], info.get("gps") or []
    alt = {r.get("timestamp"): r.get("altitude", np.nan) for r in gps}
    o["gps"] = np.array([[(r["timestamp"] - t0) / 1000.0, r.get("latitude", np.nan), r.get("longitude", np.nan), r.get("speed", np.nan), r.get("course", np.nan),
                          r.get("accuracy", np.nan), alt.get(r["timestamp"], np.nan)] for r in loc if "timestamp" in r], np.float64).reshape(-1, 7)
    if not len(o["gps"]) and gps:
        o["gps"] = np.array([[(r["timestamp"] - t0) / 1000.0, r.get("latitude", np.nan), r.get("longitude", np.nan), r.get("speed", np.nan), np.nan,
                              r.get("horizontal accuracy", np.nan), r.get("altitude", np.nan)] for r in gps if "timestamp" in r], np.float64).reshape(-1, 7)
    return o


def window(arr, t, w):
    if not len(arr):
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 4), np.float32)
    m = (arr[:, 0] >= t - w) & (arr[:, 0] <= t + w)
    a = arr[m].copy()
    a[:, 0] -= t
    return a.astype(np.float32)


def lanes_full(entry, frame):
    """-> rows [Q,6] (frame, type, direction, style, vert_start (local), n_vert), pts [V,3] (x, y normalised to the 224x384 canvas, vertex type 0 L / 1 C), 3 maps [56,96]"""
    rows, pts = [], []
    maps = [np.zeros((H_IN, W_IN), np.uint8) for _ in range(3)]
    for l in entry.get("labels", []):
        if l["category"] != "lane":
            continue
        a = l.get("attributes", {})
        code = (LANE_T.get(a.get("laneType"), 0), LANE_D.get(a.get("laneDirection"), 0), LANE_S.get(a.get("laneStyle"), 0))
        for p in l.get("poly2d", []):
            v = np.array(p["vertices"], np.float64) * SC + [0, ROW0]
            vt = p.get("types", "")
            for k, c in enumerate(code):
                if c:
                    cv2.polylines(maps[k], [np.round(v).astype(np.int32)], False, int(c), 7)
            rows.append([frame, *code, len(pts), len(v)])
            pts += [[x / W_IN, y / H_IN, 1.0 if (i < len(vt) and vt[i] == "C") else 0.0] for i, (x, y) in enumerate(v)]
    return (np.array(rows, np.float32).reshape(-1, 6), np.array(pts, np.float32).reshape(-1, 3),
            [cv2.resize(m, (96, 56), interpolation=cv2.INTER_NEAREST) for m in maps])


def boxes_full(entry, frame):
    """every box2d label, no filtering. rows [R,12] (OBJX_COLS)"""
    rows = []
    for l in entry.get("labels", []):
        b = l.get("box2d")
        if b is None or l["category"] not in CAT:
            continue
        x1, x2, y1, y2 = b["x1"] * SC, b["x2"] * SC, b["y1"] * SC + ROW0, b["y2"] * SC + ROW0
        a0 = max((x2 - x1) * (y2 - y1), 1e-6)
        vis = max(min(x2, W_IN) - max(x1, 0), 0) * max(min(y2, H_IN) - max(y1, 0), 0) / a0
        at = l.get("attributes", {})
        rows.append([frame, l.get("id", -1), CAT.index(l["category"]), B.CLS.get(l["category"], -1), x1 / W_IN, y1 / H_IN, x2 / W_IN, y2 / H_IN, vis,
                     float(bool(at.get("occluded"))), float(bool(at.get("truncated"))),
                     B.LIGHT.get(at.get("trafficLightColor", "none"), 0) if l["category"] == "traffic light" else -1])
    return rows


def pack_static(job):
    stem, out = job["stem"], Path(job["out"])
    if (out / f"{stem}.ann.npz").exists():
        return stem, "skip"
    t0 = time.time()
    try:
        items = json.load(open(SEL / f"{stem}.json"))
        N = len(items)
        frames, rows, attrs, off = [], [], [], [0]
        hr_frames = []
        A = dict(speed=np.full(N, np.nan, np.float32), ts=np.arange(N, dtype=np.float32), horizon=np.full(N, np.nan, np.float32), roll=np.full(N, np.nan, np.float32),
                 det_ok=np.zeros(N, bool), seg=np.full((N, 56, 96), 255, np.uint8), seg_ok=np.zeros(N, bool), drv=np.full((N, 56, 96), 255, np.uint8),
                 drv_ok=np.zeros(N, bool), lane=np.zeros((N, 56, 96), np.uint8), lane_ok=np.zeros(N, bool), brake=np.full((N, 3), -1, np.float32),
                 decel=np.full(N, np.nan, np.float32), tags=np.full((N, 3), -1, np.int8), kf_t=np.zeros(N, np.float32),
                 lane_cat=np.zeros((N, 56, 96), np.uint8), lane_dir=np.zeros((N, 56, 96), np.uint8), lane_style=np.zeros((N, 56, 96), np.uint8))
        xrows, xoff, lrows, lpts, loff = [], [0], [], [], [0]
        imu = {k: [] for k in ("acc", "gyr", "mag", "gps")}
        ioff = {k: [0] for k in imu}
        zi = B.zf(str(BZ / "bdd100k_info.zip"))
        names, rides = [], []
        for i, it in enumerate(items):
            img = cv2.imdecode(np.frombuffer(B.read_member(str(BZ / it["img_zip"]), it["img"]), np.uint8), cv2.IMREAD_COLOR)
            frames.append(B.jpg(B.canvas(img)))
            hr_frames.append(HRI.enc(HRI.bdd_hr(img)))
            names.append(it["name"])
            A["kf_t"][i] = it.get("t", 10.0)
            if it.get("tags"):
                A["tags"][i] = it["tags"]
            if it.get("seg"):
                s = cv2.imdecode(np.frombuffer(B.read_member(str(BZ / "bdd100k_seg_maps.zip"), it["seg"]), np.uint8), cv2.IMREAD_UNCHANGED)
                if s.ndim == 3:
                    s = s[..., 0]
                A["seg"][i], A["seg_ok"][i] = B.small(B.canvas(s, cv2.INTER_NEAREST, fill=255)), True
            if it.get("drv"):
                d = cv2.imdecode(np.frombuffer(B.read_member(str(BZ / "bdd100k_drivable_maps.zip"), it["drv"]), np.uint8), cv2.IMREAD_UNCHANGED)
                if d.ndim == 3:
                    d = d[..., 0]
                A["drv"][i], A["drv_ok"][i] = B.small(B.canvas(B.DRV_LUT[d], cv2.INTER_NEAREST, fill=255)), True
            if it.get("lab") is not None:
                bx, at = B.boxes_from(it["lab"])
                for k, (c, x1, y1, x2, y2) in enumerate(bx):
                    r = np.full(22, np.nan, np.float32)
                    r[0], r[1], r[2], r[3:7], r[9], r[10] = i, i * 1000 + k, c, [x1, y1, x2, y2], -1, 1
                    rows.append(r)
                    attrs.append(at[k])
                A["det_ok"][i] = True
                A["lane"][i], A["lane_ok"][i] = B.lane_mask(it["lab"]), True
                xrows += boxes_full(it["lab"], i)
                lr, lp, mp = lanes_full(it["lab"], i)
                lr[:, 4] += len(lpts)
                lrows.append(lr)
                lpts.append(lp)
                A["lane_cat"][i], A["lane_dir"][i], A["lane_style"][i] = mp
            off.append(len(rows))
            xoff.append(len(xrows))
            loff.append(sum(len(x) for x in lrows))
            rides.append("")
            ser = None
            if it.get("info"):
                try:
                    inf = json.loads(zi.read(it["info"]))
                    rides[-1] = str(inf.get("rideID", ""))
                    ser = imu_series(inf)
                    sp = B.speed_series(inf)
                    if sp:
                        b, dc, spd = B.brake_at(sp, it.get("t", 10.0))
                        A["brake"][i], A["decel"][i], A["speed"][i] = b, dc, spd
                except Exception:  # noqa: BLE001
                    ser = None
            for k in imu:
                w = window(ser[k], it.get("t", 10.0), GPS_WIN if k == "gps" else IMU_WIN) if ser else np.zeros((0, 7 if k == "gps" else 4), np.float32)
                imu[k].append(w)
                ioff[k].append(ioff[k][-1] + len(w))
        obj = np.stack(rows).astype(np.float32) if rows else np.zeros((0, 22), np.float32)
        arrs = dict(A, obj=obj, obj_off=np.array(off, np.int64), obj_attr=np.array(attrs, np.int8),
                    objx=np.array(xrows, np.float32).reshape(-1, len(OBJX_COLS)), objx_off=np.array(xoff, np.int64),
                    lane_rows=np.concatenate(lrows) if lrows else np.zeros((0, 6), np.float32), lane_off=np.array(loff, np.int64),
                    lane_pts=np.concatenate(lpts) if lpts else np.zeros((0, 3), np.float32), name=np.array(names), ride_id=np.array(rides))
        # lane_rows[:,4] = start index into lane_pts (global within the shard), lane_off = rows per frame
        for k in imu:
            arrs[f"imu_{k}"] = np.concatenate(imu[k]).astype(np.float32) if sum(len(x) for x in imu[k]) else np.zeros((0, 7 if k == "gps" else 4), np.float32)
            arrs[f"imu_{k}_off"] = np.array(ioff[k], np.int64)
        meta = dict(source="bdd100k", static=True, fps=10, n=N, n_obj=len(rows), split=job["split"], format="full1", objx_cols=OBJX_COLS, cats=CAT, weather=WEATHER,
                    scene=SCENE, timeofday=TOD, lane_type=LANE_T, lane_dir=LANE_D, lane_style=LANE_S, imu_win_s=IMU_WIN, gps_win_s=GPS_WIN, seconds=round(time.time() - t0, 1))
        write_shard_z(out, stem, frames, arrs, meta, hr_frames)
        return stem, f"ok N={N} objs={len(rows)} objx={len(xrows)} lanes={len(arrs['lane_rows'])} imu={len(arrs['imu_acc'])} {time.time() - t0:.0f}s"
    except Exception as e:  # noqa: BLE001
        import traceback
        return stem, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"


def write_shard_z(out, stem, frames, arrs, meta, hr_frames=None):
    out.mkdir(parents=True, exist_ok=True)
    if hr_frames and os.environ.get("HR_PACK", "1") == "1":
        HRI.write_hr(out, stem, {1: hr_frames})                              # 448x768 sidecar + marker before the .ann.npz
    off = [0]
    for b in frames:
        off.append(off[-1] + len(b))
    with open(out / f"{stem}.jpg.part", "wb") as f:
        f.write(b"".join(frames))
    os.replace(out / f"{stem}.jpg.part", out / f"{stem}.jpg")
    np.savez_compressed(out / f"{stem}.tmp.npz", jpg_off=np.array(off, np.int64), meta=json.dumps(meta), **arrs)
    os.replace(out / f"{stem}.tmp.npz", out / f"{stem}.ann.npz")


def pack_video(job):
    stem, out = job["stem"], Path(job["out"])
    if (out / f"{stem}.ann.npz").exists():
        return stem, "skip"
    t0 = time.time()
    try:
        j = json.load(open(SEL / f"{stem}.json"))
        mem = sorted(j["members"], key=lambda m: int(m.rsplit("-", 1)[1][:-4]))
        N = len(mem)
        frames, hr_frames = [], []
        for m in mem:
            img = cv2.imdecode(np.frombuffer(B.read_member(str(BZ / j["zip"]), m), np.uint8), cv2.IMREAD_COLOR)
            frames.append(B.jpg(B.canvas(img)))
            hr_frames.append(HRI.enc(HRI.bdd_hr(img)))
        ts = ((np.array([int(m.rsplit("-", 1)[1][:-4]) for m in mem]) - 1) / 5.0).astype(np.float32)
        ser, sp = None, None
        if j.get("info"):
            try:
                inf = json.loads(B.zf(str(BZ / "bdd100k_info.zip")).read(j["info"]))
                ser, sp = imu_series(inf), B.speed_series(inf)
            except Exception:  # noqa: BLE001
                pass
        speed = B.interp(sp, ts.astype(np.float64)).astype(np.float32) if sp else np.full(N, np.nan, np.float32)
        A = dict(speed=speed, ts=ts, horizon=np.full(N, np.nan, np.float32), roll=np.full(N, np.nan, np.float32), obj=np.zeros((0, 22), np.float32),
                 obj_off=np.zeros(N + 1, np.int64), obj_attr=np.zeros(0, np.int8), det_ok=np.zeros(N, bool), seg=np.full((N, 56, 96), 255, np.uint8),
                 seg_ok=np.zeros(N, bool), drv=np.full((N, 56, 96), 255, np.uint8), drv_ok=np.zeros(N, bool), lane=np.zeros((N, 56, 96), np.uint8),
                 lane_ok=np.zeros(N, bool), brake=np.full((N, 3), -1, np.float32), decel=np.full(N, np.nan, np.float32))
        for k in ("acc", "gyr", "mag", "gps"):                                  # whole-video native-rate series, time in s from the video start (same axis as `ts`)
            A[f"vimu_{k}"] = ser[k].astype(np.float64) if ser else np.zeros((0, 7 if k == "gps" else 4), np.float64)
        meta = dict(source="bdd100k", static=False, fps=5, n=N, n_obj=0, split=job["split"], video=j["video"], speed_matched=bool(sp), format="full1", mot_labels=False,
                    seconds=round(time.time() - t0, 1))
        write_shard_z(out, stem, frames, A, meta, hr_frames)
        return stem, f"ok N={N} imu={len(A['vimu_acc'])} speed={'yes' if sp else 'no'} {time.time() - t0:.0f}s"
    except Exception as e:  # noqa: BLE001
        import traceback
        return stem, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"


def run(job):
    return pack_static(job) if job["kind"] == "static" else pack_video(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None, help="override output root (tests): writes bdd_train/ bdd_val/ below it")
    ap.add_argument("--kind", default="all", help="static|video|all")
    ap.add_argument("--stop-file", default=None)
    a = ap.parse_args()
    if a.prep:
        return prep()
    jobs = json.load(open(SEL / "jobs.json"))
    if a.kind != "all":
        jobs = [j for j in jobs if j["kind"] == a.kind]
    pi, pn = (int(x) for x in a.part.split("/"))
    jobs = jobs[pi::pn]
    if a.limit:
        jobs = jobs[:a.limit]
    root = Path(a.out) if a.out else ROOT
    for j in jobs:
        j["out"] = str(root / ("bdd_val" if j["split"] == "val" else "bdd_train"))
    say(f"{len(jobs)} shards (part {a.part}) -> {root}")
    with Pool(a.workers) as p:
        for i, (stem, msg) in enumerate(p.imap_unordered(run, jobs), 1):
            say(f"[{i}/{len(jobs)}] {stem} {msg}")
            if a.stop_file and os.path.exists(a.stop_file):
                p.terminate()
                break
    say("FULL BDD PACK DONE", a.part)


if __name__ == "__main__":
    main()
