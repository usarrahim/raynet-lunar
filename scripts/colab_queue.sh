#!/bin/bash
# Training queue v2 for a Colab GPU runtime (docs/11_TRAINING_PLAN.md).
# Start:  nohup bash scripts/colab_queue.sh > /content/queue.log 2>&1 &
# Safe to start again after a disconnect: finished runs are skipped, others resume.
set -euo pipefail

DRIVE=/content/drive/MyDrive/raynet
RUNS=$DRIVE/runs_v2
DATA_DIR=/content/data
OFFICIAL=/content/official
OFFICIAL_COMMIT=fa3ef9b
WORKERS=2
STATUS=$RUNS/queue_status.txt

mkdir -p "$RUNS"
say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$STATUS"; }

# ---- setup -----------------------------------------------------------------
say "setup start ($(nvidia-smi --query-gpu=name --format=csv,noheader || echo no GPU))"
cd /content/raynet-lunar
pip install -q -e . > /dev/null
find_data() { find "$DATA_DIR" -name metadata.json -print -quit 2>/dev/null | xargs -r dirname; }
if [ -z "$(find_data)" ]; then
  say "copying data zip from Drive"
  cp "$DRIVE/data/LunarRM.zip" /content/LunarRM.zip
  mkdir -p "$DATA_DIR" && unzip -q -o /content/LunarRM.zip -d "$DATA_DIR" && rm /content/LunarRM.zip
fi
DATA=$(find_data)
[ -n "$DATA" ] || { say "ERROR: no metadata.json under $DATA_DIR"; exit 1; }
if [ ! -d "$OFFICIAL" ]; then
  git clone -q https://github.com/anderspearson206/lunar-radiomap-challenge.git "$OFFICIAL"
fi
git -C "$OFFICIAL" checkout -q "$OFFICIAL_COMMIT"
say "setup done, code $(git rev-parse --short HEAD), data $DATA"

# ---- smoke test (a few batches, about 1-2 minutes) --------------------------
python -m raynet.train --config configs/e4_raynet_58.yaml --data-root "$DATA" --epochs 1 \
  --limit-batches 3 --dev-max-batches 3 --num-workers "$WORKERS" --out /content/smoke \
  --run-name smoke --log-every 0 > /dev/null
say "smoke test ok"

# ---- our models ------------------------------------------------------------
ours() {  # ours <config> <run name>
  local cfg=$1 run=$2
  if [ -f "$RUNS/$run/val_summary.json" ]; then say "$run already done, skip"; return; fi
  say "$run train start"
  python -m raynet.train --config "configs/$cfg" --data-root "$DATA" --seed 0 \
    --num-workers "$WORKERS" --out "$RUNS" --resume auto --log-every 0
  say "$run train done, evaluating"
  python -m raynet.evaluate --run "$RUNS/$run" --split dev --data-root "$DATA" > /dev/null
  python -m raynet.evaluate --run "$RUNS/$run" --split val --data-root "$DATA" > /dev/null
  say "$run done: $(python -c "import json;print('val RMSE', round(json.load(open('$RUNS/$run/val_summary.json'))['rmse_db'],3),'dB')")"
}

ours e4_raynet_58.yaml E4_58_s0
ours e3_residual_58.yaml E3_58_s0
ours e5a_noscan_58.yaml E5a_58_s0
ours e4_raynet_415.yaml E4_415_s0

# ---- official baseline E0 (12 + 4 epochs, evaluate the stage-2 LAST checkpoint) ----
E0=E0_58_s0
if [ -f "$RUNS/$E0/val_summary.json" ]; then
  say "$E0 already done, skip"
else
  say "$E0 stage 1 start"
  python scripts/run_official.py --official "$OFFICIAL" -- --data-root "$DATA" --band 58 \
    --loss masked --phase firstU --epochs 12 --seed 0 --num-workers "$WORKERS" \
    --out "$RUNS/official" --run-name "${E0}_firstU" --resume auto --panels 0
  say "$E0 stage 2 start"
  python scripts/run_official.py --official "$OFFICIAL" -- --data-root "$DATA" --band 58 \
    --loss masked --phase secondU --epochs 4 --seed 0 --num-workers "$WORKERS" \
    --out "$RUNS/official" --run-name "${E0}_secondU" \
    --init-from "$RUNS/official/${E0}_firstU_last.pt" --resume auto --panels 0
  for split in dev val; do
    python -m raynet.evaluate --official "$RUNS/official/${E0}_secondU_last.pt" \
      --official-repo "$OFFICIAL" --split $split --data-root "$DATA" --out "$RUNS/$E0" > /dev/null
  done
  say "$E0 done"
fi

say "QUEUE DONE"
