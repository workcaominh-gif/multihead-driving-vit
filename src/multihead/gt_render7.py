"""Per-epoch 20 s video for v7 (called by world_train.py after every epoch; failures never stop training). Panels per frame of one Waymo val drive (FRONT):
detections + ego path | seg / depth | latent PCA (spatial 3x4 grid prediction) | splat re-render (when gsplat + a GPU are available).
Also appends the epoch's quick val numbers to --metrics-jsonl."""
import argparse, json, os, subprocess, sys
from pathlib import Path
os.environ.setdefault("WORLD_V7", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2, numpy as np, torch  # noqa: E402
import gt_data7 as D7  # noqa: E402
import gt_eval as E  # noqa: E402
import world as W  # noqa: E402
import pose_draw as PD  # noqa: E402

PAL = np.array([[230, 60, 60], [60, 200, 90], [70, 120, 255], [240, 200, 40], [200, 80, 220], [255, 140, 0]], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "val-shards", "out", "name", "metrics-jsonl", "epoch", "brake-decel", "code-dir", "max-eval-segs"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = E.load_ema(a.ckpt, a.code_dir or "work", dev)
    ds = D7.GT7Dataset(a.val_shards, train=False, latent=False)
    ds.segs = [s for s in ds.segs if s.waymo][:1]
    sg = ds.segs[0]
    frames = E.read_frames(sg)
    ts = list(range(W.FRAMES - 1, min(sg.n - 3 * sg.fps - 1, W.FRAMES - 1 + 200), 2))
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ("_" + a.name)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 5, (384 * 3, 224))
    for i in range(0, len(ts), 8):
        tt = ts[i:i + 8]
        out, _ = E.infer(model, [frames[t - 15:t + 1] for t in tt], dev)
        for b, t in enumerate(tt):
            im = frames[t].copy()
            for d in W.decode_objects(out, b, thr=0.3):
                x1, y1, x2, y2 = (np.array(d["box"]) * [384, 224, 384, 224]).astype(int)
                cv2.rectangle(im, (x1, y1), (x2, y2), tuple(int(c) for c in PAL[d["cls"] % 6]), 1)
                if "kp" in d and W.CLASSES[d["cls"]] == "pedestrian" and d["score"] >= 0.4:
                    PD.draw_skeleton(im, d["box"], d["kp"], th=1, r=1)
            for p in out["path"][b].numpy():
                cv2.circle(im, (int(p[0] * 384), int(p[1] * 224)), 3, (255, 255, 255), -1)
            seg = out["seg"][b].argmax(0).numpy().astype(np.uint8)
            segc = cv2.resize(cv2.applyColorMap((seg * 12).astype(np.uint8), cv2.COLORMAP_HSV), (384, 224), interpolation=cv2.INTER_NEAREST)
            dp = cv2.resize(cv2.applyColorMap(np.clip(out["depth"][b].numpy() * 40, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), (384, 224))
            lg = out["latent_grid"][b].numpy().reshape(384, -1).T if "latent_grid" in out else np.zeros((12, 384))
            u = np.linalg.svd(lg - lg.mean(0), full_matrices=False)[0][:, :3] if lg.shape[0] >= 3 else np.zeros((12, 3))
            u = (255 * (u - u.min(0)) / (np.ptp(u, 0) + 1e-6)).astype(np.uint8).reshape(3, 4, 3)
            lat = cv2.resize(u, (384, 224), interpolation=cv2.INTER_NEAREST)
            panel = np.concatenate([im, cv2.addWeighted(frames[t], 0.4, segc, 0.6, 0), cv2.addWeighted(lat, 0.6, dp, 0.4, 0)], 1)
            vw.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_dir / a.name)])
    tmp.unlink(missing_ok=True)
    print("video ->", out_dir / a.name)
    try:                                                   # v7b: per-epoch splat metrics on held-out val drives (never blocks / fails the video)
        import splat as SP
        dsr = D7.GT7Dataset(a.val_shards, train=False, latent=False, render=True)
        rec = dict(epoch=int(a.epoch or 0), checkpoint=Path(a.ckpt).name, **SP.eval_val(model.to(dev), dsr, dev))
        with open(out_dir.parent / "splat_val.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("splat val", rec)
    except Exception as e:  # noqa: BLE001
        print("splat val failed:", repr(e))


if __name__ == "__main__":
    main()
