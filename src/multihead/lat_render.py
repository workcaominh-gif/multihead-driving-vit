"""Stage A of the latent stories: for each picked drive and each checkpoint, render the 1920x720 side-by-side panel (annotated frame + latent panel),
measure it, and save raw video / npz / sheets.  PCA colours: basis fit once per drive on --basis-ckpt and reused for every checkpoint
(unless the basis explains too little of another checkpoint's tokens, then per-checkpoint PCA is used and the panel says so).
  python lat_render.py --picks picks.json --vsel work/vsel --ckpts v2_ep01=/path.pt,... --basis-ckpt v3_final --out work/ls_out
Re-running with other --ckpts only renders those (basis and metrics of the earlier ones are kept)."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = ["work/hydra", "work"]
import gt_data as G  # noqa: E402
import gt_eval as E  # noqa: E402
import gt_latent as L  # noqa: E402
import gt_render as R  # noqa: E402
import gt_render_full as F  # noqa: E402
import world as W  # noqa: E402


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def encode(frames, path, fps=10):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "15", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


class Panel(L.LatentPanel):
    def __init__(self, res, fps, speed, brake, basis=None, note=""):
        super().__init__(res, fps, speed, brake)
        self.own = (self.mu, self.vt, self.lo, self.hi)
        self.note = note
        if basis is not None:
            self.mu, self.vt, self.lo, self.hi = basis

    def evr(self, basis):
        x = self.toks[::4].reshape(-1, self.toks.shape[-1])
        mu, vt = basis[0], basis[1]
        tot = ((x - x.mean(0)) ** 2).sum()
        pr = (x - mu) @ vt.T
        return float(((pr - pr.mean(0)) ** 2).sum() / tot)

    def draw(self, i):
        p = super().draw(i)
        R.txt(p, self.note, (12, 330), 0.37, (150, 220, 255))
        return p


def sep_scores(res, sg, ts, basis):
    """patch-level separability of 3 coarse classes: above horizon / vehicle-person boxes / below horizon outside boxes; nearest-centroid balanced accuracy
    (train on even windows, test on odd), in the full 384-d token space and in the 3-colour PCA space actually shown."""
    gy, gx = (np.arange(14) + .5) / 14, (np.arange(24) + .5) / 24
    X, Y, WI = [], [], []
    for i in range(0, len(ts), 3):
        t = ts[i]
        lab = np.full((14, 24), 2, np.int64)
        hz = float(sg.horizon[t])
        lab[np.broadcast_to(gy[:, None] < hz - 0.04, (14, 24))] = 0
        lab[np.broadcast_to(np.abs(gy[:, None] - hz) <= 0.04, (14, 24))] = -1
        for r in sg.frame_rows(t).values():
            if int(r[2]) in (1, 3, 4):
                m = (gx[None, :] >= r[3]) & (gx[None, :] <= r[5]) & (gy[:, None] >= r[4]) & (gy[:, None] <= r[6])
                lab[m] = 1
        X.append(res[i]["lat_tok"].reshape(-1, res[i]["lat_tok"].shape[-1]))
        Y.append(lab.reshape(-1))
        WI.append(np.full(336, i // 3))
    X, Y, WI = np.concatenate(X), np.concatenate(Y), np.concatenate(WI)
    ok = Y >= 0
    X, Y, WI = X[ok], Y[ok], WI[ok]
    out = {}
    for name, Z in (("sep384", X), ("sep3", np.clip(((X - basis[0]) @ basis[1].T - basis[2]) / (basis[3] - basis[2] + 1e-8), 0, 1))):
        tr, te = WI % 2 == 0, WI % 2 == 1
        cs = [Z[tr & (Y == c)].mean(0) for c in range(3) if (tr & (Y == c)).sum() > 5]
        if len(cs) < 3:
            out[name] = None
            continue
        cs = np.stack(cs)
        pred = ((Z[te][:, None, :] - cs[None]) ** 2).sum(-1).argmin(1)
        accs = [float((pred[Y[te] == c] == c).mean()) for c in range(3) if (Y[te] == c).sum() > 5]
        out[name] = float(np.mean(accs))
    return out


def metrics(res, panel, sg, ts, tl_gt, tl_p, gts, zone):
    m = {}
    s = panel.surprise
    ok = np.isfinite(s)
    m["surprise_mean"], m["surprise_max"] = float(np.nanmean(s)), float(np.nanmax(s))
    m["spikes"] = int(panel.spikes.sum())
    sp = np.where(panel.spikes)[0]
    m["spikes_in_event_zone"] = int(zone[sp].sum()) if len(sp) else 0
    zin, zout = ok & zone, ok & ~zone
    m["surprise_zone"] = float(s[zin].mean()) if zin.any() else None
    m["surprise_outside"] = float(s[zout].mean()) if zout.any() else None
    m["zone_frac"] = float(zone.mean())
    xy, spd = panel.xy, np.nan_to_num(panel.speed, nan=0.0)
    A = np.c_[xy, np.ones(len(xy))]
    co, *_ = np.linalg.lstsq(A, spd, rcond=None)
    ss = ((spd - spd.mean()) ** 2).sum()
    m["map_speed_r2"] = float(1 - ((spd - A @ co) ** 2).sum() / ss) if ss > 1e-6 else None
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    spread = float(np.sqrt(xy.var(0).sum()) + 1e-8)
    m["map_step_over_spread"] = float(step.mean() / spread)
    d2 = np.linalg.norm(np.diff(xy, 2, axis=0), axis=1)
    m["map_jerk_over_step"] = float(d2.mean() / (step.mean() + 1e-8))
    tg, bp = np.array(tl_gt), np.array(tl_p)
    m["brake_p_at_true_brake"] = float(bp[tg == 1].mean()) if (tg == 1).any() else None
    m["brake_p_elsewhere"] = float(bp[tg == 0].mean()) if (tg == 0).any() else None
    errs = []
    for r, g in zip(res, gts):
        if g is None:
            continue
        gd = g["depth"]
        if gd is None or sg.depth is None:
            continue
        gd = np.asarray(gd, np.float32)
        v = np.isfinite(gd) & (gd > 0.5) & (gd < 80)
        if v.any():
            errs.append(np.abs(np.exp(r["depth"])[v] - gd[v]) / gd[v])
    m["depth_rel_err_median"] = float(np.median(np.concatenate(errs))) if errs else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True)
    ap.add_argument("--vsel", required=True)
    ap.add_argument("--ckpts", required=True, help="label=path,label=path (render order = ckpt order; basis ckpt may be absent when its basis file exists)")
    ap.add_argument("--basis-ckpt", default="v3_final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    cks = [kv.split("=", 1) for kv in a.ckpts.split(",")]
    models = {}
    for lb, pth in cks:
        models[lb], meta = E.load_ema(pth, "work", dev)
        say("loaded", lb, meta)
    picks = json.load(open(a.picks))["picks"]
    if a.only:
        picks = [p for p in picks if p["tag"] in a.only.split(",")]
    ds = G.GTDataset(a.vsel, train=False)
    for pi, pk in enumerate(json.load(open(a.picks))["picks"]):
        if pk not in picks:
            continue
        nn = f"{pi + 1:02d}_{pk['tag']}"
        sg = [s for s in ds.segs if s.ann_path.name.startswith(pk["segment"])][0]
        frames = E.read_frames(sg)
        ts = list(range(W.FRAMES - 1, min(sg.n, 215)))
        n = len(ts)
        tl_gt = [ds.brake(sg, t)[0][1] if t < sg.n - 31 else -1 for t in ts]
        gts = [ds.build(sg, t, video=frames[t - 15:t + 1]) if t < sg.n - 31 else None for t in ts]
        # event zone (window index): GT hard-brake windows, the cut-in, the sharpest turning, each +-0.5 s
        zone = np.zeros(n, bool)
        zone |= np.array(tl_gt) == 1
        yaw = np.unwrap(np.arctan2(sg.pose[:, 1, 0], sg.pose[:, 0, 0]))
        yr = np.abs(np.gradient(yaw))[ts] * 10
        zone |= yr > np.radians(8)
        if pk["stats"].get("cutin_frame", -1) > 0 and pk["tag"] == "cut_in":
            c = pk["stats"]["cutin_frame"] - 15
            zone[max(0, c - 15):c + 5] = True
        zone = np.convolve(zone.astype(float), np.ones(11), "same") > 0
        res = {}
        for lb, _ in cks:
            t0 = time.time()
            res[lb] = F.run_windows(models[lb], frames, ts, dev)
            say(nn, lb, "windows", n, f"{time.time() - t0:.0f}s")
        bfile = out / f"{nn}_basis.npz"
        mfile = out / f"{nn}_metrics.json"
        info = json.load(open(mfile)) if mfile.exists() else dict(pca_mode=None, ckpts={})
        pan = {lb: Panel(res[lb], 10, [sg.speed[t] for t in ts], tl_gt) for lb in res}
        if bfile.exists():
            z = np.load(bfile)
            basis = (z["mu"], z["vt"], z["lo"], z["hi"])
        else:
            o = pan[a.basis_ckpt].own
            basis = tuple(o)
            np.savez(bfile, mu=basis[0], vt=basis[1], lo=basis[2], hi=basis[3])
        ratios = {lb: pan[lb].evr(basis) / max(pan[lb].evr(pan[lb].own), 1e-9) for lb in res if lb != a.basis_ckpt}
        if info["pca_mode"] is None:
            info["pca_mode"] = "fixed" if (not ratios or float(np.median(list(ratios.values()))) > 0.4) else "own"
            info["basis_ckpt"] = a.basis_ckpt
        say(nn, "pca mode", info["pca_mode"], {k: round(v, 2) for k, v in ratios.items()})
        imgs_for_sheet = {}
        for lb in res:
            note = (f"colours: PCA fit once on {a.basis_ckpt}, same for every checkpoint" if info["pca_mode"] == "fixed" else "colours: PCA re-fit per checkpoint (not comparable between checkpoints)")
            P = Panel(res[lb], 10, [sg.speed[t] for t in ts], tl_gt, basis if info["pca_mode"] == "fixed" else None, note)
            tl_p = [r["brake"][1] for r in res[lb]]
            pimgs = [P.draw(i) for i in range(n)]
            imgs = [F.draw_full(frames[t], r, g, i, n, tl_p, tl_gt, f"{lb} | {pk['tag']} {sg.ann_path.name[:12]} | t={i / 10:.1f}s", g["depth"] if g is not None and sg.depth is not None else None)
                    for i, (t, r, g) in enumerate(zip(ts, res[lb], gts))]
            full = [L.side_by_side(x, y) for x, y in zip(imgs, pimgs)]
            encode(full, out / "raw" / f"{nn}__{lb}.mp4")
            P.save(out / "raw" / f"{nn}__{lb}_latent.npz")
            m = metrics(res[lb], P, sg, ts, tl_gt, tl_p, gts, zone)
            m.update(sep_scores(res[lb], sg, ts, basis))
            m["evr_fixed_over_own"] = ratios.get(lb)
            info["ckpts"][lb] = m
            sel = np.linspace(0, n - 1, 4).astype(int)
            imgs_for_sheet[lb] = (P, [cv2.resize(P.feat_rgb(int(i)), (480, 270)) for i in sel], [pimgs[int(i)][520:720] for i in range(n - 1, n)][0], P.surprise)
            cv2.imwrite(str(out / "raw" / f"{nn}__{lb}_sheet.png"), np.vstack([np.hstack([cv2.resize(full[int(i)], (960, 360)) for i in sel[:2]]), np.hstack([cv2.resize(full[int(i)], (960, 360)) for i in sel[2:]])]))
            say(nn, lb, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
        info["zone_frames"] = int(zone.sum())
        info["n_windows"] = n
        json.dump(info, open(mfile, "w"), indent=1)
        # compare sheet: raw frames row, feature-map rows per checkpoint, surprise curves, world maps
        sel = np.linspace(0, n - 1, 4).astype(int)
        rows = [np.hstack([cv2.resize(cv2.cvtColor(frames[ts[int(i)]], cv2.COLOR_RGB2BGR), (480, 270)) for i in sel])]
        font = cv2.FONT_HERSHEY_SIMPLEX
        for lb, (P, fe, mp, sc) in imgs_for_sheet.items():
            r_ = np.hstack([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in fe])
            cv2.putText(r_, lb, (8, 24), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            rows.append(r_)
        cols = [(255, 120, 120), (255, 200, 80), (120, 255, 120), (80, 220, 255), (200, 120, 255), (120, 120, 255)]
        cur = np.zeros((300, 1920, 3), np.uint8)
        top = max(float(np.nanmax(P_[3])) for P_ in imgs_for_sheet.values())
        for ci, (lb, (P, fe, mp, sc)) in enumerate(imgs_for_sheet.items()):
            pts = np.array([(int(20 + 1880 * k / (n - 1)), int(280 - 260 * sc[k] / top)) for k in range(n) if np.isfinite(sc[k])], np.int32)
            cv2.polylines(cur, [pts], False, cols[ci % 6], 2, cv2.LINE_AA)
            cv2.putText(cur, lb, (20 + 220 * ci, 22), font, 0.6, cols[ci % 6], 2, cv2.LINE_AA)
        rows.append(cur)
        maps = [m_ for _, (_, _, m_, _) in imgs_for_sheet.items()]
        while len(maps) % 3:
            maps.append(np.zeros_like(maps[0]))
        mr = [np.hstack(maps[k:k + 3]) for k in range(0, len(maps), 3)]
        rows += mr
        cv2.imwrite(str(out / f"{nn}_compare_{'+'.join(imgs_for_sheet)}.png"), np.vstack(rows))
        say("done", nn)
    say("ALL DONE")


main()
