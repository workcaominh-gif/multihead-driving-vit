#!/bin/bash
# Mac side: A100 session gt8 (needs a Drive mount by the orchestrator: writes /tmp/need_drive_mount_gt8.flag) -> else the warm L4 `lat2` (already mounted); push code to work/hydra7; start gt_job_v7.sh (waterfall, 6 h stage, no self-stop).
# Log: work/jobs/gt_v7.log on the session. Resume = run this script again with the same session.
S=${1:-gt8}; FALLBACK=${2:-lat2}; H=$(cd "$(dirname "$0")" && pwd)
export PATH="$HOME/.local/bin:$PATH"; export SSL_CERT_FILE="$HOME/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages/certifi/cacert.pem"
log() { echo "$(date +%H:%M:%S) $*"; }
al() { perl -e "alarm $1; exec @ARGV" "${@:2}"; }
if ! colab sessions 2>/dev/null | grep -q "^\[$S\]"; then
  log "trying A100 $S"; al 300 colab new -s $S --gpu A100 2>&1 | tail -1
fi
if colab sessions 2>/dev/null | grep -q "^\[$S\]"; then
  echo "import os; print('MOUNTED' if os.path.isdir('data/world_gt') else 'no')" > /tmp/lv7_chk.py
  log "NEED DRIVE MOUNT: $S"; echo "NEED DRIVE MOUNT: $S" > /tmp/need_drive_mount_$S.flag
  until al 90 colab exec -s $S -f /tmp/lv7_chk.py --timeout 60 2>&1 | grep -q MOUNTED; do sleep 15; done
  rm -f /tmp/need_drive_mount_$S.flag; log "Drive mounted on $S"
else
  log "no A100: falling back to $FALLBACK (L4, batch 4)"; S=$FALLBACK
fi
al 250 bash $H/push_code.sh $S work/hydra7
cat > /tmp/lv7_run.py <<'P'
import subprocess
sh = "export EPOCHS=40 STEPS=500 HOURS=6 HY=work/hydra7; bash work/hydra7/gt_job_v7.sh >> work/jobs/gt_v7.log 2>&1"
subprocess.Popen(['setsid', 'nohup', 'bash', '-c', sh], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('LAUNCHED')
P
al 90 colab exec -s $S -f /tmp/lv7_run.py --timeout 60 2>&1 | tail -1
log "v7 launched on $S"
