"""BDD100K packer -> shards the ground-truth world model can mix with Waymo (no teacher models).

  python gt_pack_bdd.py --prep                       build the selection + speed index (work/bddtmp/sel.json)
  python gt_pack_bdd.py --kind static|video|all --workers 3

Reads straight from the zips on Drive (nothing is extracted to Drive; only the speed index goes to local disk).
Crop: aspect-preserving. 1280x720 -> 384x216, placed on a 224x384 canvas at rows 4..220 (replicated border). Boxes / label maps follow.

STATIC shards  bdds_NNNN (+ val in bdd_val_shards): labelled keyframes, each image an independent "frame" (meta static=true). Arrays:
  jpg_off [N+1] i8, speed [N] f4 (m/s, NaN unknown), ts [N] f4 (0..), horizon/roll [N] f4 (NaN), obj [R,22] f4 (Waymo layout; only cols 0-6,9,10 set,
  others NaN; col 9 = -1, col 10 = 1), obj_off [N+1] i8, obj_attr [R] i1 (traffic light colour 1 red 2 green 3 yellow 0 off/none, -1 not a light),
  det_ok [N] bool (boxes labelled: False => detection heads masked for that frame), seg [N,56,96] u1 (cityscapes train ids 0..18, 255 ignore) + seg_ok [N] bool,
  drv [N,56,96] u1 (0 background, 1 direct, 2 alternative, 255 ignore) + drv_ok, lane [N,56,96] u1 (1 = lane marking pixel / crosswalk, 0 none) + lane_ok,
  brake [N,3] f4 (hard brake within 0.5/1/2 s, decel > 1.5 m/s2 from the 1 Hz GPS speed interpolated to 10 Hz; -1 unknown), decel [N] f4 (NaN unknown), meta (json)
VIDEO shards bddv_<video> (+ val): the 5 fps MOT-20 sequences as ordinary temporal shards (fps=5, obj empty, det_ok False for all),
  speed from the matching info json (NaN if none). Same arrays, with seg/drv/lane = 255/255/0 and *_ok False, brake -1 (the dataset recomputes brake from speed).
Lane / drivable labels come from the 2018 label json inside the zenodo zip (poly2d lanes, no curbs anywhere in the archives).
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

D = Path("data")
BZ = D / "bdd100k"
TMP = Path("work/bddtmp")
OUT_TR, OUT_VA = D / "world_gt/bdd_shards", D / "world_gt/bdd_val_shards"
W_IN, H_IN, SC, ROW0 = 384, 224, 0.3, 4
CLS = {"car": 1, "truck": 2, "bus": 2, "train": 2, "person": 3, "bike": 4, "motor": 0, "traffic sign": 5, "traffic light": 6,
       "rider": 7}            # v6: 'rider' (person on a bike / motorbike) = class 7 = IGNORE region (neither pedestrian nor bicycle in our 5-class + sign/light scheme)
RARE = {"motor", "bike", "bus", "truck", "train", "rider"}
LIGHT = {"red": 1, "green": 2, "yellow": 3, "none": 0, "NA": 0}
PER = 300
_Z = {}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def zf(p):
    if p not in _Z:
        _Z[p] = zipfile.ZipFile(p)
    return _Z[p]


def canvas(img, interp=cv2.INTER_AREA, fill=None):
    a = cv2.resize(img, (384, 216), interpolation=interp)
    c = np.zeros((H_IN, W_IN) + a.shape[2:], a.dtype)
    c[ROW0:ROW0 + 216] = a
    if fill is None:
        c[:ROW0], c[ROW0 + 216:] = a[:1], a[-1:]
    else:
        c[:] = fill
        c[ROW0:ROW0 + 216] = a
    return c


def jpg(img_bgr):
    return cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def small(lbl):
    return cv2.resize(lbl, (96, 56), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- speed -> brake (same rule as gt_data.Seg / DataSet.brake, thr 1.5)
def speed_series(info):
    t0 = info.get("startTime", 0)
    loc = [(l["timestamp"], l.get("speed", -1)) for l in info.get("locations", []) if "timestamp" in l]
    if len(loc) < 5:
        return None
    ts = np.array([(a - t0) / 1000.0 for a, _ in loc])
    v = np.array([b for _, b in loc], np.float64)
    if (v < 0).mean() > 0.2:
        return None
    v = np.where(v < 0, np.nan, v)
    ok = np.isfinite(v)
    return [float(x) for x in ts[ok]], [float(x) for x in v[ok]]


def interp(series, t):
    return np.interp(t, series[0], series[1], left=np.nan, right=np.nan) if series else np.full(np.shape(t), np.nan)


def brake_at(series, t, thr=1.5, fps=10):
    """-> brake[3], decel, speed at time t (s). Series interpolated to fps, windows like gt_data.GTDataset.brake."""
    nan = np.float32("nan")
    brake = np.full(3, -1, np.float32)
    if not series:
        return brake, nan, nan
    k0 = int(round(t * fps))
    tt = (np.arange(k0 - 6, k0 + 2 * fps + 6)) / fps
    v = interp(series, tt)
    if not np.isfinite(v).all():
        return brake, nan, np.float32(interp(series, t))
    vs = np.convolve(v, np.ones(3) / 3, mode="same")
    a = (vs[:-4] - vs[4:]) / (4.0 / fps)                    # a[i] at tt[i+2]
    sp = np.float32(interp(series, t))
    a = a[4:4 + 2 * fps + 1]                                # t .. t+2 s
    if sp < 2.0 or len(a) < 2 * fps + 1:
        return brake, nan, sp
    decel = np.float32(max(0.0, a.max()))
    idx = np.where(a > thr)[0]
    on = int(idx[0]) if len(idx) else None
    for k, T in enumerate((0.5, 1.0, 2.0)):
        brake[k] = 1.0 if (on is not None and on <= int(T * fps)) else 0.0
    return brake, decel, sp


# ---------------------------------------------------------------- labels
def boxes_from(entry, img_w=1280.0, img_h=720.0):
    rows, attr = [], []
    for l in entry.get("labels", []):
        c = CLS.get(l["category"])
        b = l.get("box2d")
        if c is None or b is None:
            continue
        x1, x2 = b["x1"] * SC, b["x2"] * SC
        y1, y2 = b["y1"] * SC + ROW0, b["y2"] * SC + ROW0
        a0 = max((x2 - x1) * (y2 - y1), 1e-6)
        cx1, cx2, cy1, cy2 = np.clip([x1, x2], 0, W_IN).tolist() + np.clip([y1, y2], 0, H_IN).tolist()
        if (cx2 - cx1) < 1.5 or (cy2 - cy1) < 1.5 or (cx2 - cx1) * (cy2 - cy1) / a0 < 0.3:
            continue
        rows.append([c, cx1 / W_IN, cy1 / H_IN, cx2 / W_IN, cy2 / H_IN])
        col = LIGHT.get(l.get("attributes", {}).get("trafficLightColor", "none"), 0)
        attr.append(col if c == 6 else -1)   # v6: boxes down to 1.5 px are kept (the trainer ignores those under 8 px instead of calling them background)
    return rows, attr


def lane_mask(entry):
    m = np.zeros((H_IN, W_IN), np.uint8)
    for l in entry.get("labels", []):
        if l["category"] != "lane":
            continue
        for p in l.get("poly2d", []):
            v = np.array(p["vertices"], np.float64) * SC + [0, ROW0]
            cv2.polylines(m, [np.round(v).astype(np.int32)], False, 255, 5)
    return (cv2.resize(m, (96, 56), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8)


DRV_LUT = np.full(256, 255, np.uint8)
DRV_LUT[0], DRV_LUT[1], DRV_LUT[2] = 1, 2, 0       # BDD labels: 0 direct, 1 alternative, 2 background


def read_member(zpath, member):
    return zf(zpath).read(member)


def write_shard(out, stem, frames, arrs, meta):
    out.mkdir(parents=True, exist_ok=True)
    off = [0]
    for b in frames:
        off.append(off[-1] + len(b))
    with open(out / f"{stem}.jpg.part", "wb") as f:
        f.write(b"".join(frames))
    os.replace(out / f"{stem}.jpg.part", out / f"{stem}.jpg")
    np.savez(out / f"{stem}.tmp.npz", jpg_off=np.array(off, np.int64), meta=json.dumps(meta), **arrs)
    os.replace(out / f"{stem}.tmp.npz", out / f"{stem}.ann.npz")


# ---------------------------------------------------------------- workers
def pack_static(job):
    stem, out, items = job["stem"], Path(job["out"]), job["items"]
    if (out / f"{stem}.ann.npz").exists():
        return stem, "skip"
    try:
        N = len(items)
        frames, rows, attrs, off = [], [], [], [0]
        A = dict(speed=np.full(N, np.nan, np.float32), ts=np.arange(N, dtype=np.float32), horizon=np.full(N, np.nan, np.float32), roll=np.full(N, np.nan, np.float32),
                 det_ok=np.zeros(N, bool), seg=np.full((N, 56, 96), 255, np.uint8), seg_ok=np.zeros(N, bool), drv=np.full((N, 56, 96), 255, np.uint8),
                 drv_ok=np.zeros(N, bool), lane=np.zeros((N, 56, 96), np.uint8), lane_ok=np.zeros(N, bool), brake=np.full((N, 3), -1, np.float32),
                 decel=np.full(N, np.nan, np.float32))
        for i, it in enumerate(items):
            img = cv2.imdecode(np.frombuffer(read_member(it["img_zip"], it["img"]), np.uint8), cv2.IMREAD_COLOR)
            frames.append(jpg(canvas(img)))
            if it.get("seg"):
                s = cv2.imdecode(np.frombuffer(read_member(str(BZ / "bdd100k_seg_maps.zip"), it["seg"]), np.uint8), cv2.IMREAD_UNCHANGED)
                if s.ndim == 3:
                    s = s[..., 0]
                A["seg"][i], A["seg_ok"][i] = small(canvas(s, cv2.INTER_NEAREST, fill=255)), True
            if it.get("drv"):
                d = cv2.imdecode(np.frombuffer(read_member(str(BZ / "bdd100k_drivable_maps.zip"), it["drv"]), np.uint8), cv2.IMREAD_UNCHANGED)
                if d.ndim == 3:
                    d = d[..., 0]
                A["drv"][i], A["drv_ok"][i] = small(canvas(DRV_LUT[d], cv2.INTER_NEAREST, fill=255)), True
            r0 = len(rows)
            if it.get("lab") is not None:
                bx, at = boxes_from(it["lab"])
                for k, (c, x1, y1, x2, y2) in enumerate(bx):
                    r = np.full(22, np.nan, np.float32)
                    r[0], r[1], r[2], r[3:7], r[9], r[10] = i, i * 1000 + k, c, [x1, y1, x2, y2], -1, 1
                    rows.append(r)
                    attrs.append(at[k])
                A["det_ok"][i] = True
                A["lane"][i], A["lane_ok"][i] = lane_mask(it["lab"]), True
            off.append(len(rows))
            if it.get("spd"):
                b, dc, sp = brake_at(it["spd"], it.get("t", 10.0))
                A["brake"][i], A["decel"][i], A["speed"][i] = b, dc, sp
        obj = np.stack(rows).astype(np.float32) if rows else np.zeros((0, 22), np.float32)
        meta = dict(source="bdd100k", static=True, fps=10, n=N, n_obj=len(rows), split=job["split"])
        write_shard(out, stem, frames, dict(A, obj=obj, obj_off=np.array(off, np.int64), obj_attr=np.array(attrs, np.int8)), meta)
        return stem, f"ok N={N} objs={len(rows)}"
    except Exception as e:  # noqa: BLE001
        import traceback
        return stem, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"


def pack_video(job):
    stem, out = job["stem"], Path(job["out"])
    if (out / f"{stem}.ann.npz").exists():
        return stem, "skip"
    try:
        z = job["zip"]
        mem = sorted(job["members"], key=lambda m: int(m.rsplit("-", 1)[1][:-4]))
        N = len(mem)
        frames = []
        for m in mem:
            img = cv2.imdecode(np.frombuffer(read_member(z, m), np.uint8), cv2.IMREAD_COLOR)
            frames.append(jpg(canvas(img)))
        ts = ((np.array([int(m.rsplit("-", 1)[1][:-4]) for m in mem]) - 1) / 5.0).astype(np.float32)
        speed = interp(job.get("spd"), ts.astype(np.float64)).astype(np.float32) if job.get("spd") else np.full(N, np.nan, np.float32)
        A = dict(speed=speed, ts=ts, horizon=np.full(N, np.nan, np.float32), roll=np.full(N, np.nan, np.float32), obj=np.zeros((0, 22), np.float32),
                 obj_off=np.zeros(N + 1, np.int64), obj_attr=np.zeros(0, np.int8), det_ok=np.zeros(N, bool), seg=np.full((N, 56, 96), 255, np.uint8),
                 seg_ok=np.zeros(N, bool), drv=np.full((N, 56, 96), 255, np.uint8), drv_ok=np.zeros(N, bool), lane=np.zeros((N, 56, 96), np.uint8),
                 lane_ok=np.zeros(N, bool), brake=np.full((N, 3), -1, np.float32), decel=np.full(N, np.nan, np.float32))
        meta = dict(source="bdd100k", static=False, fps=5, n=N, n_obj=0, split=job["split"], video=job["video"], speed_matched=bool(job.get("spd")))
        write_shard(out, stem, frames, A, meta)
        return stem, f"ok N={N} speed={'yes' if job.get('spd') else 'no'}"
    except Exception as e:  # noqa: BLE001
        import traceback
        return stem, f"ERROR {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"


def run(job):
    return pack_static(job) if job["kind"] == "static" else pack_video(job)


# ---------------------------------------------------------------- prep: selection + speed index
def prep(n_train_det=14000, n_val_det=1000, n_vid=200, n_vid_val=50, seed=0):
    TMP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    z = zf(str(BZ / "bdd100k_zenodo.zip"))
    lab = {}
    for sp in ("train", "val"):
        say("labels json", sp)
        for e in json.loads(z.read(f"bdd100k/labels/bdd100k_labels_images_{sp}.json")):
            lab[e["name"][:-4]] = dict(e, _sp=sp)
    seg_z = zf(str(BZ / "bdd100k_seg_maps.zip"))
    seg = {}
    for n in seg_z.namelist():
        if n.startswith("labels/") and n.endswith(".png"):
            sp = n.split("/")[1]
            seg[os.path.basename(n)[:-len("_train_id.png")] if n.endswith("_train_id.png") else os.path.basename(n)[:-4]] = (sp, n)
    drv = {}
    for n in zf(str(BZ / "bdd100k_drivable_maps.zip")).namelist():
        if n.startswith("labels/") and n.endswith(".png"):
            drv[os.path.basename(n).replace("_drivable_id", "")[:-4]] = (n.split("/")[1], n)
    say("seg", len(seg), "drv", len(drv), "labels", len(lab))
    z10 = {os.path.basename(n)[:-4]: n for n in zf(str(BZ / "bdd100k_images_10k.zip")).namelist() if n.endswith(".jpg")}
    z100 = {os.path.basename(n)[:-4]: n for n in zf(str(BZ / "bdd100k_images_100k.zip")).namelist() if n.endswith(".jpg")}
    info_idx = {os.path.basename(n)[:-5]: n for n in zf(str(BZ / "bdd100k_info.zip")).namelist() if n.endswith(".json")}
    say("10k imgs", len(z10), "100k imgs", len(z100), "info", len(info_idx))
    items = []
    seen = set()
    for nm, (sp, m) in sorted(seg.items()):
        if nm in z10:
            items.append(dict(name=nm, split=sp, img_zip=str(BZ / "bdd100k_images_10k.zip"), img=z10[nm], seg=m))
            seen.add(nm)
    for sp, n in (("train", n_train_det), ("val", n_val_det)):
        pool = sorted(k for k, e in lab.items() if e["_sp"] == sp and k in z100 and k not in seen)
        for nm in rng.permutation(pool)[:n]:
            items.append(dict(name=str(nm), split=sp, img_zip=str(BZ / "bdd100k_images_100k.zip"), img=z100[str(nm)]))
    zi = zf(str(BZ / "bdd100k_info.zip"))
    nd = nv = 0
    for i, it in enumerate(items):
        nm = it["name"]
        if nm in drv:
            it["drv"] = drv[nm][1]
        if nm in lab:
            it["lab"] = {"labels": [l for l in lab[nm]["labels"] if l["category"] in CLS or l["category"] == "lane"]}
            it["t"] = lab[nm].get("timestamp", 10000) / 1000.0
        if nm in info_idx:
            try:
                it["spd"] = speed_series(json.loads(zi.read(info_idx[nm])))
            except Exception:  # noqa: BLE001
                it["spd"] = None
        if i % 1000 == 0:
            say("prep", i, len(items))
    # videos
    vids = []
    for zname, sp in (("images20-track-train-1", "train"), ("images20-track-train-2", "train"), ("images20-track-train-3", "train"), ("images20-track-val-1", "val")):
        zp = str(BZ / f"{zname}.zip")
        byv = {}
        for n in zf(zp).namelist():
            if n.endswith(".jpg"):
                byv.setdefault(n.split("/")[-2], []).append(n)
        names = sorted(byv)
        k = n_vid_val if sp == "val" else n_vid
        for v in [str(x) for x in rng.permutation(names)[:k]]:
            spd = None
            if v in info_idx:
                try:
                    spd = speed_series(json.loads(zi.read(info_idx[v])))
                except Exception:  # noqa: BLE001
                    pass
            vids.append(dict(video=v, split=sp, zip=zp, members=byv[v], spd=spd))
    json.dump(dict(items=items, vids=vids), open(TMP / "sel.json", "w"))
    c = lambda k: sum(1 for i in items if i.get(k))  # noqa: E731
    say(f"PREP static {len(items)} (seg {c('seg')} drv {c('drv')} det {c('lab')} speed {c('spd')}) videos {len(vids)} (speed {sum(1 for v in vids if v['spd'])})")


def prep_extra(n_extra=30000, n_train_det=14000, seed=0):
    """v6: the OTHER det-labelled BDD train photos (v5 packed 14000 of them + the 10k-seg ones). Same seed/pool => the first n_train_det of the permutation are
    exactly the ones already packed, so we take what comes after. Photos with rare classes (motor / bike / bus / truck / train / rider) first. -> sel_extra.json"""
    TMP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    z = zf(str(BZ / "bdd100k_zenodo.zip"))
    lab = {}
    for sp in ("train", "val"):
        say("labels json", sp)
        for e in json.loads(z.read(f"bdd100k/labels/bdd100k_labels_images_{sp}.json")):
            lab[e["name"][:-4]] = dict(e, _sp=sp)
    seen = set()
    for n in zf(str(BZ / "bdd100k_seg_maps.zip")).namelist():
        if n.startswith("labels/") and n.endswith(".png"):
            seen.add(os.path.basename(n)[:-len("_train_id.png")] if n.endswith("_train_id.png") else os.path.basename(n)[:-4])
    z10 = {os.path.basename(n)[:-4] for n in zf(str(BZ / "bdd100k_images_10k.zip")).namelist() if n.endswith(".jpg")}
    z100 = {os.path.basename(n)[:-4]: n for n in zf(str(BZ / "bdd100k_images_100k.zip")).namelist() if n.endswith(".jpg")}
    seen = {k for k in seen if k in z10}                       # prep(): only seg items that are in the 10k zip were taken first
    pool = {sp: sorted(k for k, e in lab.items() if e["_sp"] == sp and k in z100 and k not in seen) for sp in ("train", "val")}
    perm = [str(x) for x in rng.permutation(pool["train"])]    # same first draw as prep()
    rest = perm[n_train_det:]
    say(f"train det pool {len(pool['train'])}, already packed {n_train_det}, remaining {len(rest)}")
    rare = [k for k in rest if any(l["category"] in RARE for l in lab[k].get("labels", []))]
    other = [k for k in rest if k not in set(rare)]
    pick = (rare + other)[:n_extra]
    say(f"extra: {len(rare)} photos with rare classes, {len(other)} others -> taking {len(pick)} ({sum(k in set(rare) for k in pick)} rare)")
    zi = zf(str(BZ / "bdd100k_info.zip"))
    info_idx = {os.path.basename(n)[:-5]: n for n in zi.namelist() if n.endswith(".json")}
    items = []
    for nm in pick:
        it = dict(name=nm, split="train", img_zip=str(BZ / "bdd100k_images_100k.zip"), img=z100[nm],
                  lab={"labels": [l for l in lab[nm]["labels"] if l["category"] in CLS or l["category"] == "lane"]}, t=lab[nm].get("timestamp", 10000) / 1000.0)
        if nm in info_idx:
            try:
                it["spd"] = speed_series(json.loads(zi.read(info_idx[nm])))
            except Exception:  # noqa: BLE001
                it["spd"] = None
        items.append(it)
    json.dump(dict(items=items), open(TMP / "sel_extra.json", "w"))
    say(f"PREP EXTRA {len(items)} photos")


def jobs_extra():
    its = json.load(open(TMP / "sel_extra.json"))["items"]
    return [dict(kind="static", stem=f"bddx_{k // PER:04d}", out=str(OUT_TR), split="train", items=its[k:k + PER]) for k in range(0, len(its), PER)]


def jobs_from_sel(kind):
    sel = json.load(open(TMP / "sel.json"))
    jobs = []
    if kind in ("static", "all"):
        for sp, out in (("train", OUT_TR), ("val", OUT_VA)):
            its = [i for i in sel["items"] if i["split"] == sp]
            for k in range(0, len(its), PER):
                jobs.append(dict(kind="static", stem=f"bdds_{'v' if sp == 'val' else ''}{k // PER:04d}", out=str(out), split=sp, items=its[k:k + PER]))
    if kind in ("video", "all"):
        for v in sel["vids"]:
            jobs.append(dict(kind="video", stem=f"bddv_{v['video']}", out=str(OUT_VA if v["split"] == "val" else OUT_TR), split=v["split"], zip=v["zip"],
                             members=v["members"], spd=v["spd"], video=v["video"]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--prep-extra", type=int, default=0, help="v6: select N more det-labelled train photos (rare classes first) -> sel_extra.json")
    ap.add_argument("--extra", action="store_true", help="v6: pack sel_extra.json into bddx_NNNN shards in bdd_shards/ (the trainer picks them up each epoch)")
    ap.add_argument("--kind", default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None, help="override output dir (tests)")
    a = ap.parse_args()
    if a.prep:
        return prep()
    if a.prep_extra:
        return prep_extra(a.prep_extra)
    jobs = jobs_extra() if a.extra else jobs_from_sel(a.kind)
    if a.limit:
        jobs = jobs[:a.limit]
    if a.out:
        for j in jobs:
            j["out"] = a.out
    say(f"{len(jobs)} shards")
    with Pool(a.workers) as p:
        for i, (stem, msg) in enumerate(p.imap(run, jobs), 1):
            say(f"[{i}/{len(jobs)}] {stem} {msg}")
    say("BDD PACK DONE")


if __name__ == "__main__":
    main()
