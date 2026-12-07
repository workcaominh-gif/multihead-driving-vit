"""v7.5 step 2: motion head, design C (camera-conditioned), trained on v7.2's cached Waymo pairs (incl. real-pixel crops with their exact K') plus MORE BDD video windows.

  --phase extract   extra BDD train windows (z, motion label) on the frozen v7 ep18 trunk + BDD val windows (the phone-like domain used for selection)
  --phase fit       K feature = exact K' on Waymo rows (log-normal noise), the v7.2 focal head's estimate on BDD rows (BDD has no calibration), which is what the deployed bundle sees.
                    Same losses as v72_train.fit_heads (per-component Huber, flat-road term, 2 s composed-pose term); 50 / 50 Waymo / BDD batches.
                    Epoch selection: mean over {Waymo dev windows, BDD val windows} x {forward, yaw} of (MAE head / MAE v7 ep18 own head).  Immutable checkpoints.
Waymo chain drift and the Q1 stop diagnostic are measured on the assembled bundle (gt_eval7 / v75_q1.py).
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

os.environ.setdefault("WORLD_V7", "1")
import v72_train as V
import gt_eval as E, gt_data7 as D7, world as W
import v75_heads as H
from v75_fit import say, save_new, focal_head, est_from_z


def run_extract(a, dev):
    model, _ = E.load_ema(a.ckpt, a.code_dir, dev)
    model.eval(); model.keep = True
    for p in model.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(7)
    dsb = D7.GT7Dataset(a.train_b, train=False, latent=False, cams=(0,))
    bi = []
    for si, sg in enumerate(dsb.segs):
        if sg.static or getattr(sg, "bdd_mo", None) is None:
            continue
        ts = [t for t in range(max(sg.fps, W.FRAMES - 1), sg.n - 3 * sg.fps - 1) if np.isfinite(sg.bdd_mo[t, 0])]
        if ts:
            bi += [(si, int(t)) for t in rng.choice(ts, size=min(max(1, a.bdd_win // 40), len(ts)), replace=False)]
    rng.shuffle(bi)
    bi = [(si, t, 0, 1.0, 0) for si, t in bi[: a.bdd_win]]
    say("extra BDD train windows", len(bi))
    tb = V.extract(model, dsb, bi, dev, a.bs, a.workers, "bdd-train2")
    dbv = D7.GT7Dataset(a.bdd_val, train=False, latent=False, cams=(0,))
    bit = []
    for si, sg in enumerate(dbv.segs):
        if sg.static or getattr(sg, "bdd_mo", None) is None:
            continue
        bit += [(si, t, 0, 1.0, 0) for t in range(max(sg.fps, W.FRAMES - 1), sg.n - 3 * sg.fps - 1, sg.fps)][:25]
    bit = bit[:400]
    vb = V.extract(model, dbv, bit, dev, a.bs, a.workers, "bdd-val")
    np.savez_compressed(os.path.join(a.cache, "motion_extra.npz"), **{f"tb_{k}": v for k, v in tb.items()}, **{f"vb_{k}": v for k, v in vb.items()})
    print("V75_MEXTRACT_END", flush=True)


def huber(x, y, beta=1.0):
    return Fn.smooth_l1_loss(x, y, beta=beta, reduction="none")


def run_fit(a, dev):
    model, _ = E.load_ema(a.ckpt, a.code_dir, dev)
    fh = focal_head(model, a.focal_ckpt, dev)
    del model
    tr = dict(np.load("work/v72out/train_feats.npz", allow_pickle=True))
    ex = dict(np.load(os.path.join(a.cache, "motion_extra.npz")))
    n0 = len(tr["z"])
    z = np.concatenate([tr["z"], ex["tb_z"]]); mo = np.concatenate([tr["motion"], ex["tb_motion"]]); mw = np.concatenate([tr["mw"], ex["tb_mw"]]); mok = np.concatenate([tr["mok"], ex["tb_mok"]])
    src = np.concatenate([tr["src"], np.ones(len(ex["tb_z"]), np.int8)])
    foc = np.concatenate([tr["focal"], np.full(len(ex["tb_z"]), np.nan)])
    zt = torch.from_numpy(z).float()
    Kest = est_from_z(fh, zt, dev)                                              # deployed K for every row
    Kgt = H.est_K(torch.from_numpy(np.nan_to_num(foc, nan=1.0)).float())
    hasgt = torch.from_numpy((src == 0) & np.isfinite(foc))
    K = torch.where(hasgt[:, None, None], Kgt, Kest)
    say("rows", len(z), "waymo", int((src == 0).sum()), "bdd", int((src == 1).sum()), "bdd extra", len(ex["tb_z"]))
    head = H.Pooled("motion", deep=True).to(dev)
    kf = H.kvec(K)
    head.zm.copy_(zt.mean(0)); head.zs.copy_(zt.std(0).clamp(min=1e-3)); head.km.copy_(kf.mean(0)); head.ks.copy_(kf.std(0).clamp(min=1e-3))
    sc = H.SC_MOTION.to(dev)
    zd, mod, mwd, mokd, Kd = zt.to(dev), torch.from_numpy(np.nan_to_num(mo)).float().to(dev), torch.from_numpy(mw).float().to(dev), torch.from_numpy(mok).to(dev), K.to(dev)
    wi, bi = np.where(src == 0)[0], np.where(src == 1)[0]
    pa, pb, pgt = [torch.as_tensor(x).to(dev) for x in (tr["pa"], tr["pb"], tr["pgt"])]
    # dev sets
    dv = torch.load(os.path.join(a.cache, "dev.pt"))["cols"]
    dvi = torch.nonzero(dv["vid"] == 0)[:, 0]
    Kdv = est_from_z(fh, dv["z"][dvi], dev)
    mdv, okdv = dv["motion"][dvi], dv["motion_ok"][dvi].bool()
    vbz = torch.from_numpy(ex["vb_z"]).float()
    Kvb = est_from_z(fh, vbz, dev)
    mvb, okvb = torch.from_numpy(np.nan_to_num(ex["vb_motion"])).float(), torch.from_numpy(ex["vb_mok"]).bool()
    ref = dict(w_fwd=float((dv["v7_motion"][dvi][okdv, 0] - mdv[okdv, 0]).abs().mean()), w_yaw=float((dv["v7_motion"][dvi][okdv, 5] - mdv[okdv, 5]).abs().mean()),
               b_fwd=float((torch.from_numpy(ex["vb_motion_v7"]).float()[okvb, 0] - mvb[okvb, 0]).abs().mean()), b_yaw=float((torch.from_numpy(ex["vb_motion_v7"]).float()[okvb, 5] - mvb[okvb, 5]).abs().mean()))
    say("dev v7 ep18 own MAE", {k: round(v, 4) for k, v in ref.items()})

    def dev_score(head):
        head.eval()
        with torch.no_grad():
            pw = head(dv["z"][dvi].to(dev), Kdv.to(dev)).cpu()
            pb_ = head(vbz.to(dev), Kvb.to(dev)).cpu()
        r = dict(w_fwd=float((pw[okdv, 0] - mdv[okdv, 0]).abs().mean()), w_yaw=float((pw[okdv, 5] - mdv[okdv, 5]).abs().mean()), b_fwd=float((pb_[okvb, 0] - mvb[okvb, 0]).abs().mean()), b_yaw=float((pb_[okvb, 5] - mvb[okvb, 5]).abs().mean()))
        r["score"] = float(np.mean([r[k] / ref[k] for k in ref]))
        head.train()
        return r

    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.03)
    rng = np.random.default_rng(0)
    ep_steps = a.steps // a.epochs
    outdir = os.path.join(a.out, "ck")
    sel = {}
    head.train()
    for st in range(1, a.steps + 1):
        idx = np.concatenate([rng.choice(wi, 4), rng.choice(bi, 4)])
        Kb = Kd[idx].clone()
        s = torch.exp(torch.randn(len(idx), device=dev) * 0.05)
        Kb[:, 0, 0] *= s; Kb[:, 1, 1] *= s
        pm = head(zd[idx], Kb)
        ok = mokd[idx]
        lm = (huber(pm / sc, mod[idx] / sc) * mwd[idx]).sum(-1)
        lm = lm[ok].mean() if ok.any() else pm.sum() * 0
        flat = ok & (mod[idx][:, 2].abs() < 0.1) & (mwd[idx][:, 2] > 0)
        if flat.any():
            lm = lm + 0.3 * huber(pm[flat][:, [2, 4]] / torch.tensor([0.1, 0.01], device=dev), mod[idx][flat][:, [2, 4]] / torch.tensor([0.1, 0.01], device=dev)).mean()
        k = rng.choice(len(pa), 4)
        ma, mb_ = head(zd[pa[k]], Kd[pa[k]]), head(zd[pb[k]], Kd[pb[k]])
        comp, Rp = V.compose_t(ma, mb_)
        g = pgt[k]
        Rg = V.rot_t(g[:, 3:])
        Re = Rp.transpose(-1, -2) @ Rg
        rv = torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], -1) / 2
        lc = huber((comp[:, :3] - g[:, :3]) / torch.tensor([20., 6., 2.], device=dev), torch.zeros(4, 3, device=dev)).sum(-1).mean() + huber(rv / torch.tensor([0.2, 0.2, 0.6], device=dev), torch.zeros(4, 3, device=dev)).sum(-1).mean()
        loss = lm + 0.2 * lc
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % ep_steps == 0:
            ep = st // ep_steps
            r = dev_score(head)
            sel[ep] = r
            say(f"ep{ep} loss {float(loss):.4f} dev", {k: round(v, 4) for k, v in r.items()})
            save_new(dict(head={k_: v.cpu() for k_, v in head.state_dict().items()}, epoch=ep, step=st, dev=r), os.path.join(outdir, f"motionC_ep{ep:02d}.pt"))
    best = min(sel, key=lambda e: sel[e]["score"])
    say("selected epoch", best, sel[best])
    json.dump(dict(selected=best, dev=sel, ref_v7_ep18=ref, args=vars(a)), open(os.path.join(a.out, f"results_v75_motion_{time.strftime('%H%M%S')}.json"), "w"), indent=1)
    print("V75_MFIT_END", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["extract", "fit"])
    ap.add_argument("--ckpt", default="data/world_gt/v7/run/ema_ep18.pt")
    ap.add_argument("--focal-ckpt", default="data/world_gt/v7_2/focal_head.pt")
    ap.add_argument("--train-b", default="work/v72tb"); ap.add_argument("--bdd-val", default="work/v71bval")
    ap.add_argument("--cache", default="work/v75cache"); ap.add_argument("--out", default="data/world_gt/v7_5")
    ap.add_argument("--code-dir", default="work"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bdd-win", type=int, default=5000); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    if os.environ.get("V75_SMOKE") == "1":
        a.bdd_win, a.steps, a.epochs = 16, 40, 2
        a.cache, a.out = a.cache + "_smoke", a.out + "_smoke"
    cap = float(os.environ.get("V75_CAP_GB", "0"))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    run_extract(a, "cuda") if a.phase == "extract" else run_fit(a, "cuda")


if __name__ == "__main__":
    main()
