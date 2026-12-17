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

STRATA_PAUSED=0

restore_strata() {
  local rc=$?
  if [ "$STRATA_PAUSED" -eq 1 ]; then
    STRATA_PAUSED=0
    echo "[Guard] Training exited (rc=$rc). Restoring strata.service & strata-gateway.service ..."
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

echo "=== [Pre-Flight] Verifying Python environment, imports, and vocoder weights ==="
test -x "$PY_BIN"
test -f "${PROJ_DIR}/pretrained_vocoder/model.ckpt"
test -f "${PROJ_DIR}/pretrained_vocoder/config.json"
"$PY_BIN" -c "import torch, onnx, onnxruntime, soxr, parselmouth, soundfile, melos_neural; assert torch.cuda.is_available(), 'CUDA unavailable!'"

echo "=== [Guard] Pausing strata-gateway.service & strata.service to free V100 VRAM & Host RAM ==="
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
# Stage 0: 28-Core CPU Feature Extraction (reuses verified 32,207-utterance shards)
# ==============================================================================
if [ ! -f "${PROJ_DIR}/data/processed/manifest.json" ]; then
  echo "=== [Stage 0] Running 28-core CPU feature & style-pair preprocessing ==="
  "$PY_BIN" -m melos_neural.preprocess \
    --gtsinger-root "/home/lance/ust-pitch-train/data/gtsinger_corpus" \
    --opencpop-root "/home/lance/ust-pitch-train/data/opencpop_corpus" \
    --extra-roots \
      "${PROJ_DIR}/data/hfa_subharmonic_1" \
      "${PROJ_DIR}/data/hfa_subharmonic_2" \
      "${PROJ_DIR}/data/VocalSet11" \
    --out-dir "${PROJ_DIR}/data/processed" \
    --workers 28
else
  echo "=== [Stage 0] Preprocessed manifest.json exists, reusing 32,207 clean shards ==="
fi

# ==============================================================================
# Stage 1 (v0.3.1): MelosSustainCoartNet v2 (80,000 Steps: 58k Bridge Flow + 22k 6-Step Vocoder STFT)
# ==============================================================================
if "$PY_BIN" -c "import torch, sys; from pathlib import Path; p=Path('${PROJ_DIR}/checkpoints_v031/sustain_coart/latest.pt'); sys.exit(0 if (p.is_file() and int(torch.load(p, map_location='cpu', weights_only=False).get('step', 0)) >= 80000) else 1)"; then
  echo "=== [Stage 1] MelosSustainCoartNet v2 already completed 80,000/80,000 steps, skipping to Stage 2 ==="
else
  echo "=== [Stage 1] Training MelosSustainCoartNet v2 (80,000 steps, Monophthong Bridge Flow) ==="
  "$PY_BIN" -m melos_neural.train_sustain_coart \
    --data-dir "${PROJ_DIR}/data/processed" \
    --vocoder-dir "${PROJ_DIR}/pretrained_vocoder" \
    --ckpt-dir "${PROJ_DIR}/checkpoints_v031/sustain_coart" \
    --d-model 256 \
    --crop-frames 320 \
    --batch-size 32 \
    --stage1a-steps 58000 \
    --stage1b-steps 22000 \
    --eval-every 2500 \
    --workers 6
fi

# ==============================================================================
# Stage 2 (v0.3.1): MelosStyleAdapterNet v2 (55,000 Steps, Batch 20 = 1.1M Calibrated Examples)
# ==============================================================================
if "$PY_BIN" -c "import torch, sys; from pathlib import Path; p=Path('${PROJ_DIR}/checkpoints_v031/style_adapter/latest.pt'); sys.exit(0 if (p.is_file() and int(torch.load(p, map_location='cpu', weights_only=False).get('step', 0)) >= 55000) else 1)"; then
  echo "=== [Stage 2] MelosStyleAdapterNet v2 already completed 55,000/55,000 steps, skipping to Stage 3 ==="
else
  echo "=== [Stage 2] Training MelosStyleAdapterNet v2 (55,000 steps, Tilt-Verified + Harmonic-Crisp) ==="
  "$PY_BIN" -m melos_neural.train_style_adapter \
    --data-dir "${PROJ_DIR}/data/processed" \
    --vocoder-dir "${PROJ_DIR}/pretrained_vocoder" \
    --ckpt-dir "${PROJ_DIR}/checkpoints_v031/style_adapter" \
    --crop-frames 256 \
    --batch-size 20 \
    --lr 2.0e-4 \
    --total-steps 55000 \
    --gan-start-step 3500 \
    --eval-every 2500 \
    --workers 6
fi

# ==============================================================================
# Stage 3: Export & Verify Opset-17 ONNX Models (6-step Bridge Flow + Zero-Gate Style Adapter)
# ==============================================================================
echo "=== [Stage 3] Exporting & Verifying Opset-17 ONNX Models ==="
"$PY_BIN" -m melos_neural.export_onnx \
  --s1-ckpt "${PROJ_DIR}/checkpoints_v031/sustain_coart/best.pt" \
  --s3-ckpt "${PROJ_DIR}/checkpoints_v031/style_adapter/best.pt" \
  --out-dir "${PROJ_DIR}/exports" \
  --s1-steps 6

echo "=== ALL MELOS v0.3.1 V100 STAGES COMPLETED SUCCESSFULLY ==="
