# Latent stories: how the model's picture of the world changed over training (2026-11-24)

Nine Waymo validation drives (not the one in `latent_evolution.mp4`), each replayed through the same checkpoints with the latent panel: encoder-feature colours (PCA to RGB), surprise = 1 - cos(predicted +1 s latent, actual), and the world-state map (2-D PCA of the pooled latent, colour = ego speed, red rings = GT hard brakes). Each video has a text band below the picture with the description of the current checkpoint, so the text is also kept here.

How to read the numbers: surprise spikes = mean + 1.5 std; 'near event' = within 0.5 s of a GT hard-brake window, a cut-in, or fast turning (the event zone covers a large share of some drives, so this is weak evidence). Colour basis: PCA fitted once per drive on v3 final and reused for every checkpoint, so colours are comparable across checkpoints (explained variance of the basis on epoch 1 is only about a third to a half of that checkpoint's own PCA, so epoch 1 is the least reliable column). Separability = balanced accuracy of nearest-centroid classification of patches into above-horizon / vehicle-or-person box / below-horizon road, in the 3 colours shown (and in the full 384-d features). Depth error = median relative error of the depth head against LiDAR. Map R2 = how well a line fits ego speed from the 2-D map position (weak when speed barely varies). Smoothness = mean step of the map path over its spread (lower is smoother). Brake P = mean 1 s brake probability at GT brake windows / elsewhere.

Checkpoints: v2 epochs 1, 6, 14, 18 (EMA); v3 final = last.pt of the v3 run (continuation of v2 with BDD100K and LiDAR depth on all Waymo drives); v5 final (brake fix + Gaussian-splat head) where listed.

## 1. hardest braking (5.7 m/s2, stops at a red light)

- Segment: `6637600600814023975_2235_000_2255_000`
- Why chosen: strongest braking in the 20 s: 5.7 m/s2 at frame 108 (ego speed up to 20.3 m/s).
- Videos: `latent_story_01_hardest_brake.mp4`, phone copy `latent_story_01_hardest_brake_small.mp4`; contact sheet `01_hardest_brake_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** The model learned early (by epoch 6) to split road, sky and trees and to see braking coming; epochs 14 to 18 changed almost nothing. v3 became much more willing to predict braking (0.80 at the true brakes) but also fires 0.26 elsewhere, so it is less selective, and its colour structure is slightly cleaner. v5 (brake fix) keeps the braking signal selective (0.40 at true brakes, 0.009 elsewhere): fewer false alarms, less confidence.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.068 / 0.188 | 13 (13) | 0.95 | 0.08 | 0.13 / 0.001 | 0.965 | 0.84 / 0.94 |
| v2 epoch 6 | 0.094 / 0.235 | 22 (21) | 0.96 | 0.10 | 0.33 / 0.011 | 0.136 | 0.84 / 0.97 |
| v2 epoch 14 | 0.083 / 0.223 | 19 (18) | 0.94 | 0.08 | 0.26 / 0.001 | 0.061 | 0.84 / 0.97 |
| v2 epoch 18 | 0.078 / 0.208 | 14 (13) | 0.95 | 0.07 | 0.26 / 0.004 | 0.059 | 0.84 / 0.97 |
| v3 final | 0.078 / 0.172 | 19 (19) | 0.92 | 0.10 | 0.80 / 0.258 | 0.067 | 0.89 / 0.97 |
| v5 final | 0.078 / 0.223 | 17 (17) | 0.97 | 0.13 | 0.40 / 0.009 | 0.066 | 0.87 / 0.97 |

Event zone: 67 of 184 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: road is already magenta and sky/trees warm, but the colours are noisy and blocky. It only half-expects the braking (probability 0.13 at true brakes vs 0.001 elsewhere), and the depth head has not learned anything yet (96% error).
- **v2 epoch 6.** Epoch 6: much cleaner split between road (magenta), sky (yellow) and trees (green); surprise rises and spikes more (22 spikes), a sign it now notices change. It predicts the braking clearly (0.33 vs 0.01) and depth error drops to 14%.
- **v2 epoch 14.** Epoch 14: boundaries get sharper and surprise settles lower (mean 0.083). Brake probability slips slightly (0.26 at true brakes, 0.001 elsewhere): more selective, a bit less confident. Depth error 6%.
- **v2 epoch 18.** Epoch 18: practically identical to epoch 14 in colours, surprise (0.078) and depth (6%). Four more epochs bought no visible change on this drive.
- **v3 final.** v3 final: the sky/road/object split is a bit more separable (88% vs 84%) and surprise peaks are lower. But brake probability is 0.80 at true brakes and 0.26 elsewhere: it now over-predicts braking. The world map is a little less ordered by speed (R2 0.92 vs 0.95).
- **v5 final.** v5 final (brake-label fix): the brake head is now selective: 0.40 at the true brakes but only 0.009 elsewhere (v3: 0.80 vs 0.26), so far fewer false alarms but less confident. Surprise and colour separability are about the same as v3 (87% vs 88%); the map follows speed a little better (R2 0.97).

## 2. highest speed (29 m/s motorway cruise)

- Segment: `2506799708748258165_6455_000_6475_000`
- Why chosen: fastest drive: mean 29.1 m/s, top 29.6 m/s.
- Videos: `latent_story_02_highest_speed.mp4`, phone copy `latent_story_02_highest_speed_small.mp4`; contact sheet `02_highest_speed_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** Nothing dramatic happens on this drive, so the numbers mostly show calm. Training steadily lowered surprise and false alarms, and the colours became cleaner. The one regression is v3's brake head, which gives 0.18 on a cruise with no braking. v5 removes that false brake alarm.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.108 / 0.233 | 15 (0) | 0.09 | 0.49 | n/a / 0.002 | 0.952 | 0.82 / 0.87 |
| v2 epoch 6 | 0.089 / 0.141 | 17 (0) | 0.16 | 0.40 | n/a / 0.013 | 0.350 | 0.85 / 0.89 |
| v2 epoch 14 | 0.078 / 0.131 | 15 (0) | 0.35 | 0.38 | n/a / 0.005 | 0.088 | 0.84 / 0.89 |
| v2 epoch 18 | 0.070 / 0.119 | 18 (0) | 0.35 | 0.38 | n/a / 0.008 | 0.088 | 0.84 / 0.90 |
| v3 final | 0.059 / 0.159 | 9 (0) | 0.54 | 0.52 | n/a / 0.181 | 0.076 | 0.84 / 0.91 |
| v5 final | 0.060 / 0.156 | 10 (0) | 0.37 | 0.52 | n/a / 0.005 | 0.080 | 0.83 / 0.91 |

Event zone: 0 of 184 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: blue sky and magenta road are already split, but the sky is patchy and green speckles appear on the road. Surprise is highest (mean 0.108) with a large spike at the very end, and depth is still untrained (95% error).
- **v2 epoch 6.** Epoch 6: sky turns into one clean blue block and a light green band marks the barrier and the horizon. Surprise falls (0.089) and depth error drops to 35%.
- **v2 epoch 14.** Epoch 14: sharper edges around the barrier and the sign, surprise 0.078, depth error 9%. The world map starts to follow speed a little (R2 0.35), though speed hardly varies here so this is weak evidence.
- **v2 epoch 18.** Epoch 18: same picture as epoch 14. Surprise 0.070, depth 9%; no visible change in what it groups together.
- **v3 final.** v3 final: lowest surprise (0.059) and fewer spikes (9 vs 18). The brake head got worse here: 0.18 average probability on a drive with no hard braking (before: below 0.02). Colour structure is essentially unchanged.
- **v5 final.** v5 final: the false braking on a motorway cruise is gone (brake probability 0.005 vs v3's 0.18). Surprise (0.060), depth error (8%) and colour separability (84%) are unchanged from v3; the map follows speed less (R2 0.37 vs 0.54, weak evidence since speed barely varies).

## 3. lots of people (rainy night in a busy city street, ego stopped)

- Segment: `17791493328130181905_1480_000_1500_000`
- Why chosen: most pedestrians and cyclists: 40.8 per frame on average, 111 distinct people/bikes.
- Videos: `latent_story_03_pedestrians.mp4`, phone copy `latent_story_03_pedestrians_small.mp4`; contact sheet `03_pedestrians_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** The model always sees the street the same way (lit shop fronts and signs versus wet road); training mainly made the colours cleaner and calmer, not different. There are no hard brakes here, so there is nothing to anticipate; v3's brake probability 0.48 while stopped is a false alarm. v5 removes the false alarm.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.082 / 0.102 | 10 (0) | 0.00 | 0.43 | n/a / 0.002 | 0.970 | 0.84 / 0.85 |
| v2 epoch 6 | 0.053 / 0.078 | 12 (0) | 0.05 | 0.55 | n/a / 0.000 | 0.186 | 0.85 / 0.86 |
| v2 epoch 14 | 0.058 / 0.077 | 11 (0) | 0.06 | 0.42 | n/a / 0.000 | 0.117 | 0.86 / 0.88 |
| v2 epoch 18 | 0.055 / 0.075 | 14 (0) | 0.06 | 0.38 | n/a / 0.000 | 0.122 | 0.86 / 0.88 |
| v3 final | 0.059 / 0.071 | 10 (0) | 0.00 | 0.41 | n/a / 0.479 | 0.087 | 0.88 / 0.89 |
| v5 final | 0.059 / 0.069 | 10 (0) | 0.03 | 0.45 | n/a / 0.000 | 0.088 | 0.88 / 0.90 |

Event zone: 0 of 181 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: pale, noisy colours; red lights and tail-light reflections show up as red blobs, but buildings, sky and road are barely separated. Surprise is the highest of all checkpoints (0.082) and flat; depth is untrained (97% error).
- **v2 epoch 6.** Epoch 6: a big step. Buildings and sky turn green/blue, the wet road yellow, the red lights stay red. Surprise drops by a third (0.053). Depth error falls to 19%. Pedestrians are not visibly a separate colour.
- **v2 epoch 14.** Epoch 14: slightly sharper edges and deeper colours; surprise 0.058. Depth error 12%. Nothing new in what is grouped together.
- **v2 epoch 18.** Epoch 18: practically identical to epoch 14.
- **v3 final.** v3 final: the three-region separation improves a little (88% vs 86%) and depth error is 8.7%. But the brake head now outputs 0.48 on average while the car is stopped in traffic, a false alarm that the v2 checkpoints did not have (about 0).
- **v5 final.** v5 final: the false braking while stopped in traffic is gone (brake probability 0.00 vs v3's 0.48). Everything else is essentially unchanged from v3: surprise 0.059, depth error 8.8%, separability 88%.

## 4. darkest drive (dark rain, reflections, headlights)

- Segment: `11901761444769610243_556_000_576_000`
- Why chosen: darkest drive: mean grey level 19/255.
- Videos: `latent_story_04_night.mp4`, phone copy `latent_story_04_night_small.mp4`; contact sheet `04_night_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** In the dark the early model was very unstable; training made it far calmer: surprise dropped from 0.32 to 0.11 and the world map got smoother. The big spike at the start (a bright light) stays in every checkpoint. The world map follows speed less after epoch 1, so smoother is not the same as more informative.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.316 / 0.789 | 8 (8) | 0.77 | 0.33 | n/a / 0.004 | 0.967 | 0.71 / 0.75 |
| v2 epoch 6 | 0.162 / 0.493 | 10 (10) | 0.45 | 0.17 | n/a / 0.020 | 0.180 | 0.72 / 0.79 |
| v2 epoch 14 | 0.118 / 0.304 | 8 (8) | 0.71 | 0.12 | n/a / 0.002 | 0.138 | 0.74 / 0.81 |
| v2 epoch 18 | 0.111 / 0.293 | 9 (9) | 0.70 | 0.12 | n/a / 0.001 | 0.137 | 0.73 / 0.82 |
| v3 final | 0.106 / 0.246 | 12 (11) | 0.59 | 0.12 | n/a / 0.008 | 0.111 | 0.76 / 0.84 |
| v5 final | 0.090 / 0.206 | 11 (10) | 0.60 | 0.11 | n/a / 0.002 | 0.106 | 0.76 / 0.86 |

Event zone: 95 of 181 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: very noisy colours, no stable regions. Huge surprise (mean 0.32, peak 0.79) at the first bright light, and the world map is a tangle (it jumps around between frames). Depth is untrained (97% error).
- **v2 epoch 6.** Epoch 6: road and sky separate, street lights and wet reflections get their own pale cyan colour. Surprise halves (0.16) and the map is smoother. Depth error 18%.
- **v2 epoch 14.** Epoch 14: calmer again (surprise 0.12, map jitter down to 0.12 from 0.33). Depth error 14%. Separation of sky/objects/road improves slightly (73%).
- **v2 epoch 18.** Epoch 18: same as epoch 14 within noise (surprise 0.11).
- **v3 final.** v3 final: best structure (75% separable, depth 11%) and lowest surprise (0.106), but the map follows speed less (R2 0.59 vs 0.78 at epoch 1), so it is smoother but encodes less about how fast the car goes. No hard brakes to test.
- **v5 final.** v5 final: slightly calmer (surprise 0.090 vs 0.106, peak 0.21 vs 0.25) with similar structure (76% separable, depth error 10.6%) and a map that is just as smooth. A small, steady gain over v3; the dark scene is still the hardest.

## 5. biggest turn (a slow manoeuvre through a car park, glare at the end)

- Segment: `4195774665746097799_7300_960_7320_960`
- Why chosen: biggest turn: heading changes by 155 degrees (peak at frame 198).
- Videos: `latent_story_05_big_turn.mp4`, phone copy `latent_story_05_big_turn_small.mp4`; contact sheet `05_big_turn_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** Training made the model calmer and the map smoother, but it never got good at this off-road, slow, tight-turn scene: structure scores barely moved (73 to 74%) and the brake head is wrong here (v3 gives more brake probability away from the real brakes). Sun glare is treated as a different kind of scene by every checkpoint.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.177 / 0.315 | 16 (16) | 0.59 | 0.34 | 0.00 / 0.001 | 0.978 | 0.73 / 0.88 |
| v2 epoch 6 | 0.119 / 0.207 | 18 (17) | 0.42 | 0.14 | 0.00 / 0.023 | 0.173 | 0.73 / 0.87 |
| v2 epoch 14 | 0.106 / 0.199 | 21 (15) | 0.48 | 0.12 | 0.01 / 0.058 | 0.131 | 0.73 / 0.89 |
| v2 epoch 18 | 0.105 / 0.182 | 19 (16) | 0.47 | 0.11 | 0.01 / 0.055 | 0.124 | 0.73 / 0.88 |
| v3 final | 0.097 / 0.149 | 19 (19) | 0.37 | 0.12 | 0.07 / 0.113 | 0.115 | 0.74 / 0.90 |
| v5 final | 0.096 / 0.162 | 18 (18) | 0.33 | 0.13 | 0.03 / 0.050 | 0.094 | 0.76 / 0.90 |

Event zone: 117 of 184 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: noisy orange trees, green ground; the sunny frame at the end turns the whole picture blue. High surprise (mean 0.177), a tangled map, and depth untrained (98% error).
- **v2 epoch 6.** Epoch 6: smoother colours, surprise down to 0.119, the map's path becomes smoother (0.15 vs 0.34). Depth error 17%. The brake head is silent at the real slow brakes (0.001).
- **v2 epoch 14.** Epoch 14: the map is now a clear curve with the real braking moments clustered in one place. Surprise 0.106, depth error 13%.
- **v2 epoch 18.** Epoch 18: virtually the same as epoch 14.
- **v3 final.** v3 final: surprise lowest (0.097), depth 11.5%. The brake head is not reliable here: 0.07 at the true brakes versus 0.11 elsewhere, i.e. it cannot tell the real brakes from the rest in a slow car park. The glare frame still looks like another world.
- **v5 final.** v5 final: small gains in depth error (9.4% vs 11.5%) and separability (76% vs 74%); surprise is the same. The brake head is quieter (0.03 at true brakes, 0.05 elsewhere), still unable to tell the slow car-park brakes from the rest.

## 6. stop-and-go (city street, stops at crossings, 5.5 m/s top speed)

- Segment: `8907419590259234067_1960_000_1980_000`
- Why chosen: stop-and-go: stopped for 8 s, 3 stop/start changes, top speed 5.5 m/s.
- Videos: `latent_story_06_stop_and_go.mp4`, phone copy `latent_story_06_stop_and_go_small.mp4`; contact sheet `06_stop_and_go_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** The picture of this drive is stable from epoch 6 on; what changed is how calmly the model reacts: the huge epoch-1 surprise at the pedestrian and bus shrank by a factor of three. The world map keeps ordering by speed, a little less in v3. v3 sees almost no change in structure and gives 0.18 brake probability at a drive with no hard brakes. v5 removes the false braking and has the lowest surprise peak.

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.163 / 0.598 | 14 (0) | 0.90 | 0.13 | n/a / 0.107 | 0.971 | 0.79 / 0.83 |
| v2 epoch 6 | 0.107 / 0.374 | 21 (0) | 0.83 | 0.09 | n/a / 0.000 | 0.134 | 0.82 / 0.87 |
| v2 epoch 14 | 0.076 / 0.241 | 18 (0) | 0.80 | 0.10 | n/a / 0.000 | 0.080 | 0.83 / 0.88 |
| v2 epoch 18 | 0.072 / 0.219 | 20 (0) | 0.82 | 0.10 | n/a / 0.000 | 0.078 | 0.83 / 0.88 |
| v3 final | 0.075 / 0.194 | 23 (0) | 0.71 | 0.12 | n/a / 0.177 | 0.075 | 0.83 / 0.89 |
| v5 final | 0.068 / 0.143 | 23 (0) | 0.73 | 0.10 | n/a / 0.000 | 0.070 | 0.82 / 0.89 |

Event zone: 0 of 183 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: coarse colours; the person crossing and the bus appear as pale patches. Surprise is high (0.16, peak 0.60) when the pedestrian steps into view, and the map orders by speed well already (R2 0.90). Depth untrained (97% error).
- **v2 epoch 6.** Epoch 6: road turns red/magenta against green sky, clearer boundaries. The pedestrian surprise peak falls from 0.60 to 0.37. Depth error 13%.
- **v2 epoch 14.** Epoch 14: the surprise peak is down to 0.24, and the bump at the bus stays visible. Depth error 8%. Colours are crisper at the kerb and parked cars.
- **v2 epoch 18.** Epoch 18: the same as epoch 14.
- **v3 final.** v3 final: peak surprise lowest (0.19) and depth error 7.5%. The speed ordering of the map is a bit weaker (R2 0.71 vs 0.82) and the brake head gives 0.18 on average although there are no hard brakes.
- **v5 final.** v5 final: lower and smoother surprise (peak 0.14 vs 0.19, mean 0.068), a smoother map (jitter 0.10), and no false braking (brake probability 0.00 vs v3's 0.18). Structure and depth are unchanged (82% separable, 7% error).

## 7. densest traffic (38 vehicles and people per frame, school crowd)

- Segment: `9243656068381062947_1297_428_1317_428`
- Why chosen: densest traffic: 38.0 vehicles/people per frame on average.
- Videos: `latent_story_07_dense_traffic.mp4`, phone copy `latent_story_07_dense_traffic_small.mp4`; contact sheet `07_dense_traffic_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** Structure is stable across the checkpoints; the big difference is the brake head, which says 'brake' almost all the time here (about 0.3 even away from the real brakes) from epoch 6 on. Surprise gets calmer with training, but v3 almost never spikes at the true brakes (0 of 4 spikes), so it did not predict them. v5 lowers the false alarms (0.20) and keeps the true-brake response (0.84).

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.118 / 0.389 | 18 (15) | 0.81 | 0.19 | 0.58 / 0.041 | 0.961 | 0.79 / 0.87 |
| v2 epoch 6 | 0.178 / 0.272 | 10 (3) | 0.34 | 0.14 | 1.00 / 0.308 | 0.105 | 0.79 / 0.90 |
| v2 epoch 14 | 0.147 / 0.228 | 11 (3) | 0.85 | 0.13 | 0.99 / 0.209 | 0.105 | 0.76 / 0.90 |
| v2 epoch 18 | 0.145 / 0.249 | 14 (4) | 0.90 | 0.12 | 0.99 / 0.311 | 0.097 | 0.77 / 0.90 |
| v3 final | 0.146 / 0.199 | 4 (0) | 0.66 | 0.19 | 0.91 / 0.285 | 0.082 | 0.78 / 0.90 |
| v5 final | 0.132 / 0.188 | 18 (0) | 0.79 | 0.18 | 0.84 / 0.195 | 0.074 | 0.80 / 0.91 |

Event zone: 32 of 183 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: blocky; sky teal, road magenta, a yellow band along the horizon and the kerb crowd. Surprise has a big spike mid-drive (0.39) near the brakes. Brake probability 0.58 vs 0.04 elsewhere, so a rough but real sense of braking. Depth untrained (96% error).
- **v2 epoch 6.** Epoch 6: cleaner regions, surprise mean up (0.178) but only 3 of 10 spikes near the true brakes. Brake probability 0.998 at true brakes but also 0.31 elsewhere, a lot of false braking in traffic. Depth error 10%.
- **v2 epoch 14.** Epoch 14: the road/horizon boundary is crisp. Surprise lower (0.147), brake 0.99 vs 0.21 elsewhere (fewer false alarms), the world map follows speed (R2 0.85). Depth error 10%.
- **v2 epoch 18.** Epoch 18: practically the same as epoch 14 (map R2 0.90, brake 0.99 vs 0.31).
- **v3 final.** v3 final: lowest peak surprise (0.20), only 4 spikes and none at the true brakes; map order weaker (R2 0.66). Brake 0.91 at true brakes versus 0.29 elsewhere. Depth error 8%. Not a clear gain over epoch 18 on this drive.
- **v5 final.** v5 final: fewer false brake alarms (0.20 elsewhere vs 0.29) while still braking at the true brakes (0.84 vs 0.91). The map follows speed better again (R2 0.79 vs 0.66), surprise is lower (0.132) and it has 18 spikes instead of 4, but none of them at the true brakes either. Depth error 7.4%.

## 8. cut-in (a car moves into the ego lane, urban boulevard)

- Segment: `7799643635310185714_680_000_700_000`
- Why chosen: a vehicle moves sideways into the ego path around frame 76 (0.5 m/s toward the path).
- Videos: `latent_story_08_cut_in.mp4`, phone copy `latent_story_08_cut_in_small.mp4`; contact sheet `08_cut_in_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** Epoch 1 barely reacts when the car cuts in; from epoch 6 the model shows a clear rise in surprise just before the cut-in (about 4 to 6 s), and that stays in every later checkpoint. Colours separate sky, roadside and road well from epoch 6. v3 is not better than v2 at spotting the event (9 of 19 spikes near events, down from 15 to 16).

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.068 / 0.123 | 16 (10) | 0.42 | 0.38 | n/a / 0.001 | 0.950 | 0.87 / 0.88 |
| v2 epoch 6 | 0.115 / 0.209 | 22 (16) | 0.63 | 0.32 | n/a / 0.000 | 0.116 | 0.89 / 0.92 |
| v2 epoch 14 | 0.092 / 0.152 | 19 (16) | 0.23 | 0.23 | n/a / 0.000 | 0.108 | 0.90 / 0.92 |
| v2 epoch 18 | 0.088 / 0.146 | 18 (15) | 0.27 | 0.23 | n/a / 0.000 | 0.101 | 0.90 / 0.92 |
| v3 final | 0.094 / 0.152 | 19 (9) | 0.33 | 0.44 | n/a / 0.029 | 0.112 | 0.90 / 0.92 |
| v5 final | 0.097 / 0.175 | 14 (10) | 0.50 | 0.36 | n/a / 0.008 | 0.086 | 0.89 / 0.92 |

Event zone: 30 of 183 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: noisy, pastel colours; sky pink, road green. Surprise is flat through the event (0.089 inside vs 0.063 outside), so it does not notice the car cutting in. Depth untrained (95% error).
- **v2 epoch 6.** Epoch 6: strong change. Surprise climbs before the cut-in (0.159 near events vs 0.105 elsewhere; 16 of 22 spikes near events) and the colours split sky, kerb furniture and road. Depth error 12%.
- **v2 epoch 14.** Epoch 14: calmer (0.092) but the rise before the cut-in is still there (0.124 vs 0.085). Cleaner edges around the barrier and bus shelter; depth error 11%.
- **v2 epoch 18.** Epoch 18: same as epoch 14 (0.115 vs 0.082).
- **v3 final.** v3 final: separability up a touch (90%), but only 9 of its 19 spikes are near events (15 to 16 in v2), and the world-map path is less smooth. No evidence that v3 predicts the cut-in better than epoch 18.
- **v5 final.** v5 final: better depth (8.6% vs 11%) and a clearer map (R2 0.50, smoother). The surprise rise around the cut-in is as strong as before (0.124 near events vs 0.091 elsewhere), with 10 of 14 spikes near events (v3: 9 of 19), so slightly more focused. Colour separability is unchanged (89%).

## 9. glare / blown-out sky (dusk residential road)

- Segment: `15488266120477489949_3162_920_3182_920`
- Why chosen: strongest glare / overexposure: 66.6% of the upper image blown out.
- Videos: `latent_story_09_glare.mp4`, phone copy `latent_story_09_glare_small.mp4`; contact sheet `09_glare_compare_*.png`; per-checkpoint raw panels, npz and sheets in `raw/`.

**Summary.** The model separates road, sky, trees and the bright overexposed sky from epoch 6, and the road lines show as crisp lines; later epochs only sharpen it a little. The surprise spike around 12 s (a car and a sign coming into view) appears in every checkpoint from epoch 6. No hard brakes here, and the brake head stays mostly quiet (at most 0.06).

| checkpoint | surprise mean / max | spikes (near event) | map R2 | smoothness | brake P true / else | depth err | separable (3 col / full) |
|---|---|---|---|---|---|---|---|
| v2 epoch 1 | 0.078 / 0.150 | 19 (0) | 0.07 | 0.43 | n/a / 0.000 | 0.968 | 0.77 / 0.93 |
| v2 epoch 6 | 0.098 / 0.235 | 15 (0) | 0.17 | 0.19 | n/a / 0.048 | 0.117 | 0.83 / 0.96 |
| v2 epoch 14 | 0.086 / 0.162 | 14 (0) | 0.09 | 0.19 | n/a / 0.020 | 0.070 | 0.82 / 0.96 |
| v2 epoch 18 | 0.082 / 0.162 | 15 (0) | 0.06 | 0.18 | n/a / 0.016 | 0.071 | 0.82 / 0.96 |
| v3 final | 0.092 / 0.207 | 12 (0) | 0.04 | 0.16 | n/a / 0.060 | 0.075 | 0.82 / 0.96 |
| v5 final | 0.078 / 0.162 | 17 (0) | 0.02 | 0.18 | n/a / 0.018 | 0.074 | 0.81 / 0.96 |

Event zone: 0 of 183 windows; PCA mode: fixed.

- **v2 epoch 1.** Epoch 1: orange trees, green road, but a blotchy sky; surprise is low (0.078) and misses the spike that later checkpoints show around 12 s. Depth untrained (97% error); the map path is a tangle.
- **v2 epoch 6.** Epoch 6: the blown-out white sky becomes a dark region, trees turn purple and red, the lane lines show as bright lines. Surprise reacts to the car and sign at about 12 s (peak 0.24). Depth error 12%.
- **v2 epoch 14.** Epoch 14: sharper tree/road boundary and crisper lane lines; surprise 0.086. Depth error 7%; the map path is smoother.
- **v2 epoch 18.** Epoch 18: practically identical to epoch 14.
- **v3 final.** v3 final: the same structure, depth error 7.5%. Lowest number of spikes (12), a slightly smoother map (0.16). The brake head gives 0.06 average, small, but still some unneeded alert on a drive with no brakes.
- **v5 final.** v5 final: calmer surprise (0.078 vs 0.092, peak 0.16 vs 0.21) and less brake probability on a drive with no brakes (0.018 vs 0.060). Depth error (7.4%) and separability (81%) are unchanged.

## Notes

- The v5 final descriptions are written from the numbers only (the v5 contact sheets `*_compare_v5_final.png` were not reviewed by eye); the v2 / v3 descriptions were written after viewing the sheets.
- `latent_stories_all.mp4` was not made: the nine videos total about 20 minutes (limit was 10).
- Drive 3 ("pedestrians") turned out to be a rainy night in a city street with the ego stopped; drive 9 ("glare") is a dusk road with a blown-out sky; drive 5 ("big turn") is a slow car-park manoeuvre. They were chosen by the scan statistics, as listed above.
- Videos are in `eval/results/fcw/world_gt/final/latent_stories/` (not committed, about 1.1 GB with the phone copies); sheets, metrics JSON and the baseline eval are committed.
- To redo or extend: `eval/fcw/hydra/lat_job.sh`, `lat_render.py`, `lat_compose.py` (Colab) and `lat_doc.py` (Mac); `launch_latent_v5.sh` appends another final checkpoint.
