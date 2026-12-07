#!/bin/bash
# v7.1 step 0 = v5 ep08, v6 ep10, v7 ep18 in ONE gt_eval7.py call on the locked Waymo test split (+ dev for the brake temperature, BDD val, held-out zoom).
# Runs on gt7 beside the v7.1 training: waits until >= NEED_MB GPU memory is free (cap 3 h), then caps its own allocation at EVAL_MEM_GB. T4: EVAL_AMP=fp16.
# Output Drive world_gt/v7_1/step0/; log work/jobs/step0.log -> STEP0_END; self-stop cap STEP0_CAP (90m).
# v71_job.sh calls it in the epoch-1 pause; v71_step0_after.sh re-runs it after V71_END if no step0.json came out.
HY=work/hydra71; D=data; G=$D/world_gt; OUT=$G/v7_1/step0; J=work/jobs; mkdir -p $J work/v71val_out; for i in $(seq 1 18); do [ -d $G/v7_1 ] && break; sleep 10; done; mkdir -p $OUT
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONPATH=$HY:work VIDEOMAE_DIR=work EVAL_AMP=${EVAL_AMP:-bf16} EVAL_MEM_GB=${EVAL_MEM_GB:-7} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WORLD_V7=1 INPUT_SCALE=2 S4=1 RENDER_HEAD=1 GS_UP=2 HR_IMAGES=1 FOCAL_HEAD=1 FUTURE_3D=1 LATENT_DELTA=1 LATENT_MODE=grid BDD_IMU_BRAKE=1
[ "$1" = "--run" ] || { exec 9>$J/step0.lock; flock -n 9 || exit 0; }
if [ "$1" != "--run" ]; then timeout -k 30 ${STEP0_CAP:-90m} bash $0 --run 9>&-; echo "$(date +%T) wrapper rc=$?" >> $J/step0.log; cp $J/step0.log $OUT/; grep -q STEP0_END $J/step0.log || echo STEP0_END >> $J/step0.log; exit 0; fi
{
echo "$(date +%T) STEP0 queued $(nvidia-smi --query-gpu=name,memory.free --format=csv,noheader) amp=$EVAL_AMP"
for i in $(seq 1 ${WAIT_ITERS:-360}); do F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ $F -ge ${NEED_MB:-9000} ] && break; [ $i = 1 ] && echo "$(date +%T) waiting for ${NEED_MB:-9000} MiB free (now $F)"; sleep 30; done
[ $F -ge ${NEED_MB:-9000} ] || { echo "$(date +%T) FAIL: only $F MiB free"; echo STEP0_END; exit 0; }
[ -f work/modeling_finetune.py ] || wget -q -O work/modeling_finetune.py https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py
python -c "import timm, einops" 2>/dev/null || pip install -q timm einops
V71_ONLY=val python -u $HY/v71_data.py
timeout -k 20 90m python -u $HY/gt_eval7.py --ckpt $G/v7/run/ema_ep18.pt $G/v6/run/ema_ep10.pt $G/v5/run/ema_ep08.pt --run v7ep18 v6 v5 \
  --env - INPUT_SCALE=1,S4=0,HR_IMAGES=0 INPUT_SCALE=1,S4=0,HR_IMAGES=0 --split $G/v7/val_split.json --waymo-val work/v71val --bdd-val work/v71bval \
  --parts dev,test --dev-limit ${DEVL:-16} --bdd-limit ${BDDL:-20} --bs ${BS:-4} --bdd-video-step 5 --focal-windows 150 --out work/v71val_out/step0.json
echo "$(date +%T) eval rc=$?"
cp work/v71val_out/step0.json* $OUT/
echo "$(date +%T) STEP0_END"; cp $J/step0.log $OUT/
} >> $J/step0.log 2>&1
