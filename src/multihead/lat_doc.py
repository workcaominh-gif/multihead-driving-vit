"""Mac side: write docs/latent_stories_2026-11-24.md from picks.json + <NN>_<tag>_metrics.json + descriptions.json (no numpy needed).
  python3 lat_doc.py --stories eval/results/fcw/world_gt/final/latent_stories --desc docs/latent_stories_descriptions.json --out docs/latent_stories_2026-11-24.md"""
import argparse
import json
from pathlib import Path

LABEL = {"v2_ep01": "v2 epoch 1", "v2_ep06": "v2 epoch 6", "v2_ep14": "v2 epoch 14", "v2_ep18": "v2 epoch 18", "v3_final": "v3 final", "v5_final": "v5 final"}
ORDER = list(LABEL)
f = lambda v, p=2: "n/a" if v is None else f"{v:.{p}f}"  # noqa: E731

ap = argparse.ArgumentParser()
ap.add_argument("--stories", required=True)
ap.add_argument("--desc", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
S = Path(a.stories)
picks = json.load(open(S / "picks.json"))["picks"]
desc = json.load(open(a.desc))
L = ["# Latent stories: how the model's picture of the world changed over training (2026-11-24)", "",
     "Nine Waymo validation drives (not the one in `latent_evolution.mp4`), each replayed through the same checkpoints with the latent panel: "
     "encoder-feature colours (PCA to RGB), surprise = 1 - cos(predicted +1 s latent, actual), and the world-state map (2-D PCA of the pooled latent, colour = ego speed, red rings = GT hard brakes). "
     "Each video has a text band below the picture with the description of the current checkpoint, so the text is also kept here.", "",
     "How to read the numbers: surprise spikes = mean + 1.5 std; 'near event' = within 0.5 s of a GT hard-brake window, a cut-in, or fast turning (the event zone covers a large share of some drives, so this is weak evidence). "
     "Colour basis: PCA fitted once per drive on v3 final and reused for every checkpoint, so colours are comparable across checkpoints (explained variance of the basis on epoch 1 is only about a third to a half of that checkpoint's own PCA, so epoch 1 is the least reliable column). "
     "Separability = balanced accuracy of nearest-centroid classification of patches into above-horizon / vehicle-or-person box / below-horizon road, in the 3 colours shown (and in the full 384-d features). "
     "Depth error = median relative error of the depth head against LiDAR. Map R2 = how well a line fits ego speed from the 2-D map position (weak when speed barely varies). Smoothness = mean step of the map path over its spread (lower is smoother). "
     "Brake P = mean 1 s brake probability at GT brake windows / elsewhere.", "",
     "Checkpoints: v2 epochs 1, 6, 14, 18 (EMA); v3 final = last.pt of the v3 run (continuation of v2 with BDD100K and LiDAR depth on all Waymo drives); v5 final (brake fix + Gaussian-splat head) where listed.", ""]
for i, pk in enumerate(picks):
    tag = pk["tag"]
    nn = f"{i + 1:02d}_{tag}"
    m = json.load(open(S / f"{nn}_metrics.json"))
    d = desc[tag]
    L += [f"## {i + 1}. {d['title']}", "", f"- Segment: `{pk['segment']}`", f"- Why chosen: {pk['why']}.", f"- Videos: `latent_story_{nn}.mp4`, phone copy `latent_story_{nn}_small.mp4`; contact sheet `{nn}_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.", "",
          f"**Summary.** {d['summary']}", ""]
    L += ["| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |", "|---|---|---|---|---|---|---|---|"]
    for c in ORDER:
        if c in m["ckpts"]:
            x = m["ckpts"][c]
            L.append(f"| {LABEL[c]} | {f(x['surprise_mean'], 3)} / {f(x['surprise_max'], 3)} | {x['spikes']} ({x['spikes_in_event_zone']}) | {f(x['map_speed_r2'])} | {f(x['map_step_over_spread'])} | {f(x['brake_p_at_true_brake'])} / {f(x['brake_p_elsewhere'], 3)} | {f(x['depth_rel_err_median'], 3)} | {f(x.get('sep3'))} / {f(x.get('sep384'))} |")
    L += ["", f"Event zone: {m['zone_frames']} of {m['n_windows']} windows; PCA mode: {m['pca_mode']}.", ""]
    for c in ORDER:
        if c in d["ck"]:
            L.append(f"- **{LABEL[c]}.** {d['ck'][c]}")
    L.append("")
Path(a.out).write_text("\n".join(L))
print("wrote", a.out)
