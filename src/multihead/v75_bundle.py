"""v7.5 bundle: ONE checkpoint = v7 ep18 trunk (EMA) + every private head + v7.2 focal + brake calibration + manifest.

  python v75_bundle.py --heads V7_5/heads_XXXX.pt --motion V7_5/ck/motionC_epNN.pt [--motion-mode C|ep18] --out V7_5/v7_5.pt

Loading: gt_eval.load_ema(ckpt) detects the 'v75' key and calls v75_heads.attach(), which swaps model.forward for trunk-then-private-heads; gt_eval7.py and reality_view.py (--ckpt v7_5.pt) need nothing else.
Heads: depth (v7.3 ep12 private decoder), speed / path3 / horizon / roll / decel (design-C pooled heads from v75_fit.py), vel / dims / fut3d (per-cell object head, only the outputs that beat v7 on dev),
motion (design C, v75_motion.py, or the trunk's own ep18 head), focal (v7.2), brake: Platt calibration of the trunk's brake logits (v7.2, fitted on dev drives).
"""
import argparse, json, os, sys, time
import torch

os.environ.setdefault("WORLD_V7", "1")
import gt_eval as E
import v75_heads as H

G = "data/world_gt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", default=G + "/v7/run/ema_ep18.pt")
    ap.add_argument("--heads", required=True); ap.add_argument("--motion", default=None); ap.add_argument("--motion-mode", default="C", choices=["C", "ep18"])
    ap.add_argument("--depth", default=G + "/v7_3/v7ep18/depth_head_ep12.pt"); ap.add_argument("--focal", default=G + "/v7_2/focal_head.pt"); ap.add_argument("--brake", default=G + "/v7_2/brake_calib.json")
    ap.add_argument("--fit-results", default=None); ap.add_argument("--out", default=G + "/v7_5/v7_5.pt"); ap.add_argument("--code-dir", default="work")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    dev = "cpu"
    model, meta = E.load_ema(a.trunk, a.code_dir, dev)
    hd = torch.load(a.heads, map_location="cpu", weights_only=False)
    cfg = dict(hd["cfg"])
    cfg["pooled"] = dict(cfg["pooled"])
    cal = json.load(open(a.brake))
    cfg["brake_cal"] = [[cal["params"][k]["a"], cal["params"][k]["b"]] for k in ("0.5", "1.0", "2.0")]
    mck = None
    if a.motion_mode == "C":
        mck = torch.load(a.motion, map_location="cpu", weights_only=False)
        cfg["pooled"]["motion"] = dict(kind="motion", conv=False, deep=True)
    b = H.Bundle(model, cfg)
    st = b.state_dict()
    dck = torch.load(a.depth, map_location="cpu", weights_only=False)
    b.depth.load_state_dict(dck["head"])
    fck = torch.load(a.focal, map_location="cpu", weights_only=False)
    b.focal.load_state_dict(fck["focal"])
    for k, v in hd["state"].items():
        assert k in st and st[k].shape == v.shape, k
    missing = b.load_state_dict(hd["state"], strict=False)
    if mck is not None:
        b.pooled["motion"].load_state_dict(mck["head"])
    sd = {k: v.cpu() for k, v in b.state_dict().items()}
    ck = torch.load(a.trunk, map_location="cpu", weights_only=False)
    out = {k: ck[k] for k in ("ema", "model", "epoch", "step", "labels") if k in ck and (k != "model" or "ema" not in ck)}
    res = hd.get("results", {})
    man = dict(version="v7.5", built=time.strftime("%Y-%m-%d %H:%M"), trunk=dict(file=os.path.basename(a.trunk), epoch=ck.get("epoch")), heads={
        "depth": dict(source=a.depth, kind="v7.3 private decoder (up/tower/depth)", dev_absrel=dck.get("dev_absrel"), epoch=dck.get("epoch")),
        "focal": dict(source=a.focal, kind="v7.2 focal head", from_epoch=fck.get("from_epoch")),
        "brake": dict(source=a.brake, kind="v7.2 Platt calibration of trunk brake logits (a, b per horizon 0.5/1/2 s)", params=cal["params"]),
        "motion": dict(source=a.motion if mck is not None else "trunk ep18 head (unchanged)", mode=a.motion_mode, dev=mck.get("dev") if mck else None, epoch=mck.get("epoch") if mck else None)},
        fit_source=a.heads, dev_v7_own=res.get("dev_v7_own"))
    for k in ("speed", "path3", "horizon", "roll", "decel"):
        if k in res:
            man["heads"][k] = dict(source=a.heads, chosen=res[k]["chosen"], variants=res[k]["variants"], dev_v7_own=res["dev_v7_own"].get(k))
    man["heads"]["objects"] = dict(source=a.heads, use=(cfg.get("obj") or {}).get("use", []), fit=res.get("obj"))
    out["v75"] = dict(cfg=cfg, state=sd, manifest=man)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(out, a.out)
    json.dump(man, open(a.out.replace(".pt", "_manifest.json"), "w"), indent=1, default=str)
    print("wrote", a.out, os.path.getsize(a.out) / 1e6, "MB", "cfg", json.dumps(cfg)[:400])
    # reload check through the same path gt_eval7 / reality_view use
    m2, _ = E.load_ema(a.out, a.code_dir, dev)
    assert hasattr(m2, "v75"), "bundle did not attach"
    print("reload OK: attached", sorted(m2.v75.pooled.keys()), "obj", m2.v75.obj is not None)


if __name__ == "__main__":
    main()
