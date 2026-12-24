#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TMPDIR="/home/lance/.tmp"
mkdir -p "$TMPDIR"

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"

PROJ_DIR="/home/lance/Project/melos-neural"
PY_BIN="${PROJ_DIR}/.venv/bin/python"
export PYTHONPATH="${PROJ_DIR}/src:${PROJ_DIR}:${PYTHONPATH:-}"

cd "$PROJ_DIR"
mkdir -p "${PROJ_DIR}/logs" "${PROJ_DIR}/exports_routea"

STRATA_PAUSED=0

restore_strata() {
  local rc=$?
  if [ "$STRATA_PAUSED" -eq 1 ]; then
    STRATA_PAUSED=0
    echo "[Guard] Route A exited (rc=$rc). Restoring strata.service & strata-gateway.service ..."
    systemctl --user start strata.service strata-gateway.service || true
    sleep 6
    local st
    st=$(systemctl --user is-active strata.service strata-gateway.service strata-tunnel.service 2>&1 || true)
    echo "[Guard] Services state: $(echo "$st" | tr '\n' ' ')"
  fi
  exit "$rc"
}
trap restore_strata EXIT
trap 'exit 143' INT TERM

echo "=== [Pre-Flight 1] Verifying Python environment, corpora & disk space (strata stays ACTIVE) ==="
test -x "$PY_BIN"
test -f "${PROJ_DIR}/pretrained_vocoder/model.ckpt"
test -f "${PROJ_DIR}/pretrained_vocoder/config.json"
test -d "/home/lance/ust-pitch-train/data/gtsinger_corpus"
test -d "/home/lance/ust-pitch-train/data/opencpop_corpus"
df -h /home/lance
"$PY_BIN" -c "import torch, onnx, onnxruntime, soxr, parselmouth, soundfile, scipy, melos_neural.hnsep_transient_model, melos_neural.preprocess_hnsep, melos_neural.train_hnsep_transient, melos_neural.export_hnsep_onnx; print('Imports OK; CUDA available:', torch.cuda.is_available())"

# ==============================================================================
# Stage 0: 32-Core CPU Apache-2.0 Corpus Builder (strata.service stays ACTIVE!)
# ==============================================================================
ROUTEA_DATA_DIR="${PROJ_DIR}/data/hnsep_routea"
if [ ! -f "${ROUTEA_DATA_DIR}/manifest.json" ]; then
  echo "=== [Stage 0] Running 32-core CPU Apache-2.0 SMS + 1.45ms HPSS corpus builder (strata ACTIVE) ==="
  systemctl --user is-active strata.service strata-gateway.service || true
  "$PY_BIN" -m melos_neural.preprocess_hnsep \
    --gtsinger-root "/home/lance/ust-pitch-train/data/gtsinger_corpus" \
    --opencpop-root "/home/lance/ust-pitch-train/data/opencpop_corpus" \
    --extra-roots \
      "${PROJ_DIR}/data/hfa_subharmonic_1" \
      "${PROJ_DIR}/data/hfa_subharmonic_2" \
      "${PROJ_DIR}/data/VocalSet11" \
    --out-dir "${ROUTEA_DATA_DIR}" \
    --workers 32
else
  echo "=== [Stage 0] Found existing ${ROUTEA_DATA_DIR}/manifest.json, reusing Stage 0 banks ==="
fi

echo "=== [Pre-Flight 2] Verifying Stage 0 manifest & CPU trainer sanity BEFORE pausing strata ==="
"$PY_BIN" -c "
import json
from pathlib import Path
from melos_neural.hnsep_transient_model import MelosHnsepTransientNet
from melos_neural.train_hnsep_transient import RouteAHnsepDataset
m = json.loads(Path('${ROUTEA_DATA_DIR}/manifest.json').read_text(encoding='utf-8'))
c = m['counts']
assert c['harm_tr'] > 0 and c['breath_tr'] > 0 and c['trans_tr'] > 0 and c['real_tr'] > 0, f'Empty bank: {c}'
ds = RouteAHnsepDataset('${ROUTEA_DATA_DIR}', crop_samples=88064, is_val=True)
sample = ds[0]
assert len(sample) == 9 and sample[0].shape[0] == 88064
net = MelosHnsepTransientNet().eval()
print('[Pre-Flight 2] OK:', c)
"

# ==============================================================================
# GPU Guard: Pause strata-gateway & strata ONLY after Stage 0 & Pre-Flight 2 pass
# ==============================================================================
echo "=== [Guard] Pausing strata-gateway.service & strata.service to free V100 VRAM ==="
systemctl --user stop strata-gateway.service strata.service
STRATA_PAUSED=1

VRAM_FREED=0
for i in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  echo "[Guard] Current V100 VRAM used: ${used} MiB (check $i/30)"
  if [ "${used:-99999}" -lt 1000 ]; then
    VRAM_FREED=1
    break
  fi
  sleep 2
done
if [ "$VRAM_FREED" -ne 1 ]; then
  echo "[Guard] ERROR: V100 VRAM failed to drop below 1000 MiB; aborting and restoring Strata!"
  exit 1
fi

# ==============================================================================
# Stage 1: V100 FP16+GradScaler Training (40,000 Steps, Resume-Safe)
# ==============================================================================
CKPT_DIR="${PROJ_DIR}/checkpoints_routea/hnsep_transient"
if "$PY_BIN" -c "import torch, sys; from pathlib import Path; p=Path('${CKPT_DIR}/latest.pt'); sys.exit(0 if (p.is_file() and int(torch.load(p, map_location='cpu', weights_only=False).get('step', 0)) >= 40000) else 1)"; then
  echo "=== [Stage 1] MelosHnsepTransientNet already completed 40,000/40,000 steps, skipping to export ==="
else
  echo "=== [Stage 1] Training MelosHnsepTransientNet on V100 (40,000 steps, batch=24, FP16+GradScaler) ==="
  "$PY_BIN" -m melos_neural.train_hnsep_transient \
    --data-dir "${ROUTEA_DATA_DIR}" \
    --vocoder-dir "${PROJ_DIR}/pretrained_vocoder" \
    --ckpt-dir "${CKPT_DIR}" \
    --crop-samples 88064 \
    --batch-size 24 \
    --total-steps 40000 \
    --warmup-steps 1000 \
    --lr 3.0e-4 \
    --vocoder-start-step 4000 \
    --vocoder-every 4 \
    --eval-every 2000 \
    --log-every 100 \
    --workers 6
fi

# ==============================================================================
# Stage 2: Export & Verify Opset-17 neural/melos-hnsep.onnx
# ==============================================================================
OUT_ONNX="${PROJ_DIR}/exports_routea/melos-hnsep.onnx"
echo "=== [Stage 2] Exporting & Verifying Opset-17 ${OUT_ONNX} ==="
"$PY_BIN" -m melos_neural.export_hnsep_onnx \
  --ckpt "${CKPT_DIR}/best.pt" \
  --out-onnx "${OUT_ONNX}"

sha256sum "${OUT_ONNX}"
echo "=== ROUTE A TRAINING & ONNX EXPORT COMPLETED SUCCESSFULLY ==="
