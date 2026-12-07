#!/bin/bash
# RUN v7 = world-model R&D run on the 'full' repack (docs/v7_plan.md). Waterfall: starts on whatever full/ shards exist and rescans every epoch.
# v7c (24/11, hot resume from v7 last.pt): ZOOM_MIN zoom-out (wide lenses) + FOCAL_HEAD, SPLAT_RES=2 (render loss at 224x384), SPLAT_OFFS adds 1-2 s earlier (behind) views.
# Stage 1: HOURS=6 cap, resumable (re-running the same command resumes from $V/run/last.pt). NO self-stop.   env: EPOCHS STEPS HOURS BATCH INPUT_SCALE S4 RENDER_HEAD GS_UP (2 = 112x192 splats) SPLAT_DYN SPLAT_XCAM HR_IMAGES
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WORLD_V7=1 INPUT_SCALE=${INPUT_SCALE:-2} S4=${S4:-1} RENDER_HEAD=${RENDER_HEAD:-1} GS_UP=${GS_UP:-2} SPLAT_DYN=${SPLAT_DYN:-1} SPLAT_XCAM=${SPLAT_XCAM:-1} HR_IMAGES=${HR_IMAGES:-1} LATENT_MODE=${LATENT_MODE:-grid} BDD_IMU_BRAKE=${BDD_IMU_BRAKE:-1} SIDE_FRAC=${SIDE_FRAC:-0.25} SOURCE_MIX=${SOURCE_MIX:-0.5,0.15,0.35} ZOOM_MIN=${ZOOM_MIN:-0.65} FOCAL_HEAD=${FOCAL_HEAD:-1} SPLAT_RES=${SPLAT_RES:-2} SPLAT_OFFS=${SPLAT_OFFS:-0,-6,6,-10,-20} LATENT_DELTA=${LATENT_DELTA:-1} FUTURE_3D=${FUTURE_3D:-1} BRAKE_OVERSAMPLE=1 BRAKE_POS_WEIGHT=1.0 LOW_SPEED_MASK=0
D=data; G=$D/world_gt; F=$G/full; V=$G/v7
HY=${HY:-work/hydra7}
export PYTHONPATH=$HY:work VIDEOMAE_DIR=work
mkdir -p $V/run $V/videos work/jobs work/v7w work/v7b work/v7val
[ -f work/modeling_finetune.py ] || wget -q -O work/modeling_finetune.py https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py
which ffmpeg >/dev/null || (apt-get -qq install -y ffmpeg >/dev/null 2>&1)
# ---- gsplat (splats stay ON in v7)
pip install -q ninja jaxtyping rich 2>&1 | tail -1
TAG=$(python - <<'P'
import torch
v = torch.__version__.split('+')[0].split('.')
print(f"pt{v[0]}{v[1]}cu{torch.version.cuda.replace('.', '')}")
P
)
pip install -q gsplat --no-deps --index-url https://docs.gsplat.studio/whl/$TAG 2>&1 | tail -2 || true
python -c "import gsplat" 2>/dev/null || pip install -q gsplat 2>&1 | tail -2
python -c "import gsplat; print('gsplat', gsplat.__version__)" || { echo "$(date +%T) FAIL: gsplat does not import"; exit 3; }
GPU=$(python -c 'import torch;print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30))')
echo "$(date +%T) v7 start on $GPU  RES=$INPUT_SCALE S4=$S4"
if python -c 'import torch,sys;sys.exit(0 if torch.cuda.get_device_properties(0).total_memory>3.5e10 else 1)'; then B=${BATCH:-8}; else B=${BATCH:-4}; fi
# ---- dev / locked-test split of the Waymo val drives (manifest on Drive, deterministic by segment hash)
python $HY/gt_val_split.py --val $F/waymo_val --out $V/val_split.json || true
# ---- warm start: v6 weights if present (heads remapped), else v5
INIT=""; for c in $G/v6/run/last.pt $G/v5/run/last.pt; do [ -f $c ] && { INIT="--init-from $c"; break; }; done
echo "$(date +%T) init: [$INIT] batch=$B"
(cp -n $F/waymo_val/*.ann.npz $F/waymo_val/*.jpg $F/waymo_val/*.c2.jpg $F/waymo_val/*.c3.jpg work/v7val/ 2>/dev/null &)
run() {
python -u $HY/world_train.py --gt --brake-decel 1.5 --shards work/v7w work/v7b --sync-from $F/waymo_train --sync-extra $F/bdd_train work/v7b \
  --min-shards ${MIN_SHARDS:-30} --gt-val work/v7val --gt-out $V $INIT --checkpoint $D/jepa/vn_ft/vn_jepa_prod.pt --run work/gtrun7 --mirror $V/run --stop-file $V/run/STOP \
  --epochs ${EPOCHS:-40} --steps ${STEPS:-500} --batch $1 --workers ${WORKERS:-10} --hours ${HOURS:-6} --label-tag "gt_v7c_full_res${INPUT_SCALE}_s4${S4}_zoom${ZOOM_MIN}_sres${SPLAT_RES}_ldelta${LATENT_DELTA}_f3d${FUTURE_3D}" 2>&1 | tee -a work/jobs/gt_v7_run.log
}
run $B
if grep -q "OutOfMemoryError" work/jobs/gt_v7_run.log; then
  B2=$((B/2)); echo "$(date +%T) OOM at batch $B: retry with batch $B2 (resumes from last.pt)"; run $B2
fi
if grep -q "Traceback" work/jobs/gt_v7_run.log && ! grep -q "training done" work/jobs/gt_v7_run.log; then
  echo "$(date +%T) FAIL: training crashed"; tail -30 work/jobs/gt_v7_run.log; exit 5
fi
O=$V/reality; bash $HY/v7_reality.sh $V/run/ema_ep$(printf %02d $(python -c "import torch;print(torch.load('$V/run/last.pt',map_location='cpu',weights_only=False)['epoch'])")).pt $O/final || true
echo "$(date +%T) v7 stage END (rerun the same command to resume)"
