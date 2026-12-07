"""v7 evaluation = gt_eval.py's Acc on the dev and the locked-test halves of the Waymo val drives (manifest from gt_val_split.py) plus BDD val.
Perception / world metrics only (detection by class / size / distance, depth vs LiDAR, motion / path, latent, seg, brake, speed). Model selection uses `dev` only.
  WORLD_V7=1 python gt_eval7.py --ckpt $V/run/last.pt --run v7 --waymo-val DIR --bdd-val DIR --split $V/val_split.json --out $V/eval_v7.json
v7.1: several checkpoints in ONE call (same code, windows, thresholds): --ckpt A B C --run v5 v6 v7 --env INPUT_SCALE=1,S4=0 INPUT_SCALE=1,S4=0 -
(each runs in a child process with its env overrides; the merged file has {"runs": {name: report}}). Adds brake probabilities calibrated by a Platt
temperature fitted on dev and applied to test, the hard-brake drive, and held-out-zoom focal error (--focal-windows N)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
os.environ.setdefault("WORLD_V7", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HARD_DRIVE = "902001779062034993"


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+"); ap.add_argument("--run", nargs="+", default=["v7"]); ap.add_argument("--env", nargs="+", default=None)
    ap.add_argument("--waymo-val"); ap.add_argument("--bdd-val"); ap.add_argument("--split"); ap.add_argument("--out")
    ap.add_argument("--code-dir", default="work"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--waymo-stride", type=int, default=5)
    ap.add_argument("--bdd-video-step", type=int, default=4); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--max-win", type=int, default=None)
    ap.add_argument("--parts", default="dev,test"); ap.add_argument("--dev-limit", type=int, default=None, help="drives of the dev half (temperature fit / quick val)")
    ap.add_argument("--bdd-limit", type=int, default=None); ap.add_argument("--focal-windows", type=int, default=0)
    return ap


def platt(P, Y):
    """fit p' = sigmoid(a logit(p) + b) per horizon (Newton) -> [[a, b], ...]"""
    import numpy as np
    res = []
    for k in range(P.shape[1]):
        m = Y[:, k] >= 0
        p = np.clip(P[m, k], 1e-7, 1 - 1e-7); y = Y[m, k]
        w = np.array([1.0, 0.0])
        if 0 < y.sum() < len(y):
            X = np.stack([np.log(p / (1 - p)), np.ones_like(p)], 1)
            nll = lambda v: float(np.mean(np.logaddexp(0, X @ v) - y * (X @ v)))  # noqa: E731
            for _ in range(60):
                q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
                g = X.T @ (q - y); H = (X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(2)
                d, s = np.linalg.solve(H, g), 1.0
                while s > 1e-4 and nll(w - s * d) > nll(w):
                    s /= 2
                w = w - s * d
        res.append([round(float(w[0]), 5), round(float(w[1]), 5)])
    return res


def focal_heldout(E, W, model, ds, dev, n, bs):
    """Waymo test windows re-scaled about the centre (0.45 and 1.9 lie outside the v7.1 training range 0.55-1.6; border reflected, no black frame):
    median |log error| of fu / W, against the constant 1.07 answer."""
    import cv2, numpy as np
    segs = [s for s in ds.segs if s.waymo and s.full]
    if not segs:
        return None
    per = max(1, n // len(segs))
    wins = [(s, int(t)) for s in segs for t in np.linspace(W.FRAMES - 1, s.n - 1, per + 2)[1:-1]][:n]
    res = {}
    for sc in (0.45, 0.7, 1.0, 1.4, 1.9):
        pr, gt = [], []
        for i in range(0, len(wins), bs):
            clips = []
            for s, t in wins[i:i + bs]:
                c = ds.read_clip(s, t)
                h, w = c.shape[1:3]
                A = cv2.getRotationMatrix2D((w / 2, h / 2), 0, sc)
                clips.append(np.stack([cv2.warpAffine(np.ascontiguousarray(f), A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101) for f in c]))
                gt.append(float(s.cam_K[0][0]) / W.W_IN * sc)
            pr += E.infer(model, clips, dev)[0]["focal"].numpy().tolist()
        e, e0 = np.abs(np.log(np.array(pr) / np.array(gt))), np.abs(np.log(1.07 / np.array(gt)))
        res[str(sc)] = dict(n=len(gt), unseen=sc in (0.45, 1.9), gt_median=round(float(np.median(gt)), 3), pred_median=round(float(np.median(pr)), 3),
                            median_log_err_pct=round(float(np.median(e)) * 100, 2), const_1p07_log_err_pct=round(float(np.median(e0)) * 100, 2))
    return res


def single(a):
    import numpy as np
    import torch
    import gt_eval as E
    import gt_data7 as D7
    import gt_val_split as VS
    import world as W
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and os.environ.get("EVAL_MEM_GB"):          # share a GPU with a training job: this process can never grow past the cap
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["EVAL_MEM_GB"]) * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
    model, meta = E.load_ema(a.ckpt[0], a.code_dir, dev)
    rep = dict(run=a.run[0], **meta, input_scale=W.RES, stride4=W.S4, waymo_stride=a.waymo_stride)
    parts = a.parts.split(",")
    if a.waymo_val:
        ds = D7.GT7Dataset(a.waymo_val, train=False, latent=False)
        man = VS.load_or_make(a.waymo_val, a.split) if a.split else VS.split([s.name for s in ds.segs])
        rep["split"] = dict(n_dev=len(man["dev"]), n_test=len(man["test"]), frozen=bool(man.get("complete", True)))
        allsegs = ds.segs
        temp = None
        for part in ("dev", "test"):
            if part not in parts:
                continue
            names = set(man[part])
            ds.segs = [s for s in allsegs if s.name in names][: a.dev_limit if part == "dev" else a.limit]
            if not ds.segs:
                continue
            acc = E.Acc("waymo_" + part)
            E.run_dataset(model, ds, dev, lambda sg: acc, lambda sg: list(range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.waymo_stride)), a.bs, latent=False, limit=a.limit, tag=part, max_win=a.max_win)
            r = rep["waymo_" + part] = dict(n_segments=len(ds.segs), **acc.report())
            if acc.P:
                P, Y = np.array(acc.P, np.float64), np.array(acc.Y)
                if part == "dev" or temp is None:
                    temp = platt(P, Y)
                    rep["brake_temp"] = dict(ab_per_horizon=temp, fitted_on=part)
                Pc = np.stack([1 / (1 + np.exp(-(w[0] * np.log(np.clip(P[:, k], 1e-7, 1 - 1e-7) / (1 - np.clip(P[:, k], 1e-7, 1 - 1e-7))) + w[1]))) for k, w in enumerate(temp)], 1)
                r["brake_calibrated"] = {nm: E.brake_stats(Pc[Y[:, k] >= 0, k], Y[Y[:, k] >= 0, k], np.array(acc.S)[Y[:, k] >= 0], boot=0) for k, nm in enumerate(E.BRAKE_NAMES)}
                for si, s in enumerate(ds.segs):
                    m = np.array(acc.S) == si
                    if HARD_DRIVE in s.name and m.any():
                        r["hard_brake_drive"] = dict(name=s.name, n=int(m.sum()), n_pos_1s=int((Y[m, 1] == 1).sum()), max_p1s=round(float(P[m, 1].max()), 4),
                                                     max_p1s_cal=round(float(Pc[m, 1].max()), 4),
                                                     mean_p1s_on_pos=round(float(P[m & (Y[:, 1] == 1), 1].mean()), 4) if (Y[m, 1] == 1).any() else None)
            if part == "test" or "test" not in parts:
                if a.focal_windows and meta.get("has_focal_head"):
                    r["focal_heldout_zoom"] = focal_heldout(E, W, model, ds, dev, a.focal_windows, a.bs)
    if a.bdd_val:
        ds = D7.GT7Dataset(a.bdd_val, train=False, latent=False)
        if a.bdd_limit:
            ds.segs = [s for s in ds.segs if not s.static][:a.bdd_limit] + [s for s in ds.segs if s.static][:2]
        st, vi = E.Acc("bdd_static"), E.Acc("bdd_video")
        E.run_dataset(model, ds, dev, lambda sg: st if sg.static else vi, lambda sg: list(range(sg.n)) if sg.static else list(range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.bdd_video_step)),
                      a.bs, tag="bdd", limit=a.limit, max_win=a.max_win)
        rep["bdd"] = dict(static=st.report(), video=vi.report())
    return rep


def main():
    a = parser().parse_args()
    if len(a.ckpt) == 1:
        rep = single(a)
    else:
        assert len(a.run) == len(a.ckpt)
        rep = dict(runs={})
        skip = {"--ckpt", "--run", "--env", "--out"}
        rest, on = [], False
        for x in sys.argv[1:]:
            if x.startswith("--"):
                on = x.split("=")[0] not in skip
            if on:
                rest.append(x)
        for i, (c, n) in enumerate(zip(a.ckpt, a.run)):
            env = dict(os.environ)
            if a.env and a.env[i] != "-":
                env.update(kv.split("=", 1) for kv in a.env[i].split(","))
            out = f"{a.out}.{n}.json"
            rc = subprocess.run([sys.executable, "-u", __file__, "--ckpt", c, "--run", n, "--out", out] + rest, env=env).returncode
            rep["runs"][n] = json.loads(Path(out).read_text()) if rc == 0 else dict(failed_rc=rc)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
