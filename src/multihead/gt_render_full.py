"""Full-head renderer for the ground-truth world model: every head on one frame. Ground-truth labels only, no teachers.

  python gt_render_full.py --ckpt $G/v3/run/last.pt --run v3 --waymo-val $G/val_shards --bdd-val $G/bdd_val_shards --out DIR
Writes DIR/<run>_waymo_val_20s.mp4, DIR/<run>_bdd_val_20s.mp4 (1280x720 H.264 yuv420p faststart), contact sheets + full-size PNG frames,
and DIR/<run>_bdd_static_NN.png (prediction left, ground truth right) for a few BDD keyframes.

Layers (prediction thick, ground truth thin, as in gt_render.draw): semantic segmentation (Cityscapes palette, 35%), drivable area (green = direct,
orange = alternative, outlined), lane markings (magenta), objects with distance / relative speed / future centres / corridor entry, traffic-light colour
labels (coloured dot + text), ego path, horizon + roll, brake probability bars / red border / timeline with GT onsets, predicted depth inset
(near = warm; GT LiDAR returns as dots when the shard has them).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gt_data as G  # noqa: E402
import gt_eval as E  # noqa: E402
import gt_latent as L  # noqa: E402
import gt_render as R  # noqa: E402
import world as W  # noqa: E402

OW, OH = R.OW, R.OH
SEG_RGB = np.array([(128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35),
                    (152, 251, 152), (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)], np.uint8)
LIGHT_BGR = [(160, 160, 160), (0, 0, 255), (0, 200, 0), (0, 220, 255)]
SEG_ALPHA = 0.30


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def up(m, interp=cv2.INTER_NEAREST):
    return cv2.resize(m, (OW, OH), interpolation=interp)


def compose(rgb, seg, drv, lane_prob, lane_thr=0.9):
    """rgb frame (any size) + head maps at 56x96 -> RGB 1280x720 with seg / drivable / lane layers"""
    img = cv2.resize(rgb, (OW, OH)).astype(np.float32)
    if seg is not None:
        sc = up(SEG_RGB[np.clip(seg, 0, 18)]).astype(np.float32)
        valid = up((seg != 255).astype(np.uint8))[..., None].astype(np.float32)
        img = img * (1 - SEG_ALPHA * valid) + sc * SEG_ALPHA * valid
    img = img.astype(np.uint8)
    if drv is not None:
        for cls, col, a in ((1, (0, 230, 60), 0.15), (2, (255, 150, 0), 0.15)):
            m = up((drv == cls).astype(np.uint8))
            if m.any():
                fill = img.copy()
                fill[m > 0] = col
                img = cv2.addWeighted(fill, a, img, 1 - a, 0)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, col, 2, cv2.LINE_AA)
    if lane_prob is not None:
        lm = up((lane_prob > lane_thr).astype(np.uint8))
        lm = cv2.dilate(lm, np.ones((3, 3), np.uint8))
        img[lm > 0] = (255, 0, 255)
    return img


def window_results(out, b):
    """per-window dict for gt_render.draw + the extra head maps"""
    dets = W.decode_objects(out, b, thr=0.25)
    for d in dets:
        if d["cls"] == 6:
            cx = min(max(int((d["box"][0] + d["box"][2]) / 2 * W.GRID_W), 0), W.GRID_W - 1)
            cy = min(max(int((d["box"][1] + d["box"][3]) / 2 * W.GRID_H), 0), W.GRID_H - 1)
            pr = torch.softmax(out["light"][b, :, cy, cx], 0).numpy()
            d["light"], d["light_p"] = int(pr.argmax()), float(pr.max())
    return dict(dets=dets, brake=torch.sigmoid(out["brake"][b]).numpy(), decel=float(out["decel"][b]), speed=float(out["speed"][b]), path=out["path"][b].numpy(),
                horizon=float(out["horizon"][b]), roll=float(out["roll"][b]), seg=out["seg"][b].argmax(0).numpy().astype(np.uint8),
                drv=out["drv"][b].argmax(0).numpy().astype(np.uint8), lane=torch.sigmoid(out["lane"][b]).numpy(), depth=out["depth"][b].numpy())


def run_windows(model, frames, ts, dev, bs=8):
    res = []
    model.keep = True                                                            # tokens / z come out of the same forward pass (no second encoder pass)
    for i in range(0, len(ts), bs):
        out, _ = E.infer(model, [frames[t - W.FRAMES + 1:t + 1] for t in ts[i:i + bs]], dev)
        for b in range(len(ts[i:i + bs])):
            r = window_results(out, b)
            r.update(lat_tok=out["lat_tok"][b].numpy(), lat_z=out["lat_z"][b].numpy(), lat_pool=out["lat_pool"][b].numpy(), latent=out["latent"][b].numpy())
            res.append(r)
    model.keep = False
    return res


def finish(imgs, panel_imgs, panel, out, name, fps_out, with_panel):
    if with_panel:
        imgs = [L.side_by_side(a, b) for a, b in zip(imgs, panel_imgs)]
        panel.save(out / f"{name}_latent.npz")
        L.panel_sheet(panel_imgs, out / f"{name}_latent_panel_sheet.png")
    R.encode(imgs, out / f"{name}.mp4", fps_out, size=(imgs[0].shape[1], imgs[0].shape[0]))
    save_pngs(imgs, out, name)


def depth_inset(img, depth_log, gt_depth, x0, y0, w=336, h=196):
    d = np.exp(depth_log)
    v = np.clip(1 - np.log(np.clip(d, 1, 80)) / np.log(80), 0, 1)               # near = 1 (warm), far = 0 (cool)
    col = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col = cv2.resize(col, (w, h), interpolation=cv2.INTER_NEAREST)
    if gt_depth is not None:
        ys, xs = np.where(np.isfinite(gt_depth) & (gt_depth > 0.5))
        for y, x in zip(ys, xs):
            vv = np.clip(1 - np.log(np.clip(float(gt_depth[y, x]), 1, 80)) / np.log(80), 0, 1)
            c = cv2.applyColorMap(np.array([[int(vv * 255)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0].tolist()
            p = (int((x + 0.5) / 48 * w), int((y + 0.5) / 28 * h))
            cv2.circle(col, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(col, p, 2, c, -1, cv2.LINE_AA)
    img[y0:y0 + h, x0:x0 + w] = col
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1)
    R.txt(img, "depth: pred (GT LiDAR dots), warm = near", (x0, y0 + h + 16), 0.42)


def draw_full(frame_rgb, r, gt, i, n, tl_p, tl_gt, title, gt_depth=None):
    base = compose(frame_rgb, r["seg"], r["drv"], r["lane"])
    img = R.draw(base, r, gt, i, n, tl_p, tl_gt)
    for d in r["dets"]:                                                          # traffic-light colour labels
        if d["cls"] == 6 and "light" in d:
            b = d["box"]
            p = R.px((b[2], b[1]))
            cv2.circle(img, (p[0] + 8, p[1] + 8), 7, LIGHT_BGR[d["light"]], -1, cv2.LINE_AA)
            cv2.circle(img, (p[0] + 8, p[1] + 8), 7, (255, 255, 255), 1, cv2.LINE_AA)
            R.txt(img, f"{E.LIGHT_NAMES[d['light']]} {d['light_p']:.2f}", (p[0] + 20, p[1] + 13), 0.45, LIGHT_BGR[d["light"]])
    depth_inset(img, r["depth"], gt_depth, OW - 356, 20)
    R.txt(img, title, (OW // 2 - 200, 18), 0.5)
    R.txt(img, "seg: Cityscapes palette | drivable: green direct, orange alternative | lanes: magenta (P>0.9, head trained with pos_weight 8) | boxes: thick pred, thin green GT", (20, OH - 100), 0.42)
    return img


def pick_waymo(ds, which):
    if which not in ("auto", None):
        if which.isdigit():
            return int(which)
        return [i for i, s in enumerate(ds.segs) if which in s.ann_path.name][0]
    best, bs = 0, -1
    for si, sg in enumerate(ds.segs):
        if sg.n < 230:
            continue
        ts = range(W.FRAMES - 1, min(sg.n - 31, 215), 5)
        npos = sum(int(ds.brake(sg, t)[0][1] == 1) for t in ts)
        score = (10 if sg.depth is not None else 0) + min(npos, 8) + (3 if (sg.speed[:210] < 1.0).any() and (sg.speed[:210] > 3).any() else 0)
        if score > bs:
            best, bs = si, score
    return best


def pick_bdd_video(ds):
    best, bs = None, -1
    for si, sg in enumerate(ds.segs):
        if sg.static or sg.n < 130 or not np.isfinite(sg.speed).any():
            continue
        ts = range(W.FRAMES - 1, min(sg.n - 3 * sg.fps - 1, 115), 2)
        npos = sum(int(ds.brake(sg, t)[0][1] == 1) for t in ts)
        score = min(npos, 8) + (3 if np.nanmax(sg.speed[:130]) > 3 else 0)
        if score > bs:
            best, bs = si, score
    return best


def save_pngs(imgs, out, stem, k=4):
    for j, i in enumerate(np.linspace(0, len(imgs) - 1, k).astype(int)):
        cv2.imwrite(str(out / f"{stem}_frame{j + 1}.png"), imgs[i])
    tw = 640
    sm = [cv2.resize(imgs[int(i)], (tw, imgs[0].shape[0] * tw // imgs[0].shape[1])) for i in np.linspace(0, len(imgs) - 1, 6)]
    cv2.imwrite(str(out / f"{stem}_sheet.png"), np.vstack([np.hstack(sm[:3]), np.hstack(sm[3:])]))


def waymo_video(model, ds, si, dev, out, run, seconds=20, panel_on=True):
    sg = ds.segs[si]
    frames = E.read_frames(sg)
    ts = list(range(W.FRAMES - 1, min(sg.n, seconds * 10 + W.FRAMES - 1)))
    res = run_windows(model, frames, ts, dev)
    tl_p = [r["brake"][1] for r in res]
    tl_gt = [ds.brake(sg, t)[0][1] if t < sg.n - 31 else -1 for t in ts]
    imgs = []
    for i, (t, r) in enumerate(zip(ts, res)):
        gt = ds.build(sg, t, video=frames[t - 15:t + 1]) if t < sg.n - 31 else None
        imgs.append(draw_full(frames[t], r, gt, i, len(ts), tl_p, tl_gt, f"{run} | Waymo val {sg.ann_path.name[:18]} | t={i / 10:.1f}s",
                              gt["depth"] if gt is not None and sg.depth is not None else None))
    name = f"{run}_waymo_val_20s"
    panel, pimgs = None, None
    if panel_on:
        panel = L.LatentPanel(res, 10, [sg.speed[t] for t in ts], tl_gt)
        pimgs = [panel.draw(i) for i in range(len(ts))]
    finish(imgs, pimgs, panel, out, name, 10, panel_on)
    say("wrote", name, "segment", sg.ann_path.name, "frames", len(imgs))
    return dict(segment=sg.ann_path.name[:-8], frames=len(imgs))


def bdd_video(model, ds, si, dev, out, run, seconds=20, panel_on=True):
    sg = ds.segs[si]
    frames = E.read_frames(sg)
    nwin = int(seconds * sg.fps)
    ts = list(range(W.FRAMES - 1, min(sg.n, nwin + W.FRAMES - 1)))
    res = run_windows(model, frames, ts, dev)
    tl_p = [r["brake"][1] for r in res]
    tl_gt = [ds.brake(sg, t)[0][1] if t < sg.n - 3 * sg.fps - 1 else -1 for t in ts]
    rep = max(1, round(10 / sg.fps))
    panel = L.LatentPanel(res, sg.fps, [sg.speed[t] for t in ts], [-1] * len(ts)) if panel_on else None
    imgs, pimgs = [], []
    for i, (t, r) in enumerate(zip(ts, res)):
        im = draw_full(frames[t], r, None, i, len(ts), tl_p, tl_gt, f"{run} | BDD val {sg.ann_path.name[:20]} ({sg.fps} fps) | t={i / sg.fps:.1f}s")
        imgs += [im] * rep
        if panel_on:
            pimgs += [panel.draw(i)] * rep
    name = f"{run}_bdd_val_20s"
    finish(imgs, pimgs, panel, out, name, 10, panel_on)
    say("wrote", name, "sequence", sg.ann_path.name, "frames", len(imgs))
    return dict(sequence=sg.ann_path.name[:-8], fps=sg.fps, frames=len(imgs))


def bdd_static_pngs(model, ds, dev, out, run, k=8):
    """prediction (left) vs ground-truth seg / drivable / lane / boxes (right) on labelled BDD keyframes"""
    cand = [(si, t) for si, sg in enumerate(ds.segs) if sg.static and sg.lab["seg"] is not None for t in range(0, sg.n, max(1, sg.n // 3)) if sg.lab["seg"][1][t]]
    rng = np.random.default_rng(1)
    for j, ix in enumerate(rng.permutation(len(cand))[:k]):
        si, t = cand[ix]
        sg = ds.segs[si]
        clip = ds.read_clip(sg, t)
        out_, _ = E.infer(model, [clip], dev)
        r = window_results(out_, 0)
        g = ds.build(sg, t, video=clip)
        left = draw_full(clip[0], r, None, 0, 1, [0.0], None, f"{run} prediction")
        lane = g["lane"].astype(np.float32) if g["lane_ok"] else None
        gtimg = compose(clip[0], g["seg"] if g["seg_ok"] else None, g["drv"] if g["drv_ok"] else None, lane, 0.5)
        gtimg = cv2.cvtColor(gtimg, cv2.COLOR_RGB2BGR)
        for m in np.where(g["obj_valid"])[0]:
            b = g["obj_box"][m]
            cv2.rectangle(gtimg, R.px(b[:2]), R.px(b[2:]), (0, 255, 0), 2)
            if g["obj_cls"][m] == 6 and g["obj_attr"][m] >= 0:
                p = R.px((b[2], b[1]))
                cv2.circle(gtimg, (p[0] + 8, p[1] + 8), 7, LIGHT_BGR[int(g["obj_attr"][m])], -1, cv2.LINE_AA)
        R.txt(gtimg, "ground truth: seg, drivable, lanes, boxes, light colour", (20, 30), 0.6)
        cv2.imwrite(str(out / f"{run}_bdd_static_{j + 1:02d}.png"), np.hstack([cv2.resize(left, (960, 540)), cv2.resize(gtimg, (960, 540))]))
    say("wrote BDD static PNGs", k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", default="run")
    ap.add_argument("--waymo-val")
    ap.add_argument("--bdd-val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-dir", default="work")
    ap.add_argument("--waymo-seg", default="auto")
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--no-latent-panel", action="store_true", help="skip the latent-space panel (on by default)")
    ap.add_argument("--n-static", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    say("loaded", meta)
    info = dict(run=a.run, **meta)
    if a.waymo_val:
        ds = G.GTDataset(a.waymo_val, train=False)
        info["waymo"] = waymo_video(model, ds, pick_waymo(ds, a.waymo_seg), dev, out, a.run, a.seconds, not a.no_latent_panel)
    if a.bdd_val:
        ds = G.GTDataset(a.bdd_val, train=False)
        bdd_static_pngs(model, ds, dev, out, a.run, a.n_static)
        info["bdd"] = bdd_video(model, ds, pick_bdd_video(ds), dev, out, a.run, a.seconds, not a.no_latent_panel)
    import json
    (out / f"{a.run}_render_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
