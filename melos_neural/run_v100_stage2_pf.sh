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
    echo "[Guard] Scheme 2 exited (rc=$rc). Restoring strata.service & strata-gateway.service ..."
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

echo "=== [Pre-Flight] Verifying Python environment & frozen PC-NSF-HiFiGAN vocoder ==="
test -x "$PY_BIN"
test -f "${PROJ_DIR}/pretrained_vocoder/model.ckpt"
"$PY_BIN" -c "import torch, onnx, onnxruntime, melos_neural; assert torch.cuda.is_available(), 'CUDA unavailable!'"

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

echo "=== [Stage 2-PF] Training MelosPitchFormantNet (18,000 steps @ 192f, batch=16) ==="
"$PY_BIN" -m melos_neural.train_pitch_formant \
  --data-dir "${PROJ_DIR}/data/processed" \
  --vocoder-dir "${PROJ_DIR}/pretrained_vocoder" \
  --ckpt-dir "${PROJ_DIR}/checkpoints_v040/pitch_formant" \
  --crop-frames 192 \
  --batch-size 16 \
  --total-steps 18000 \
  --gan-start-step 2000 \
  --lr 2.2e-4 \
  --eval-every 2000 \
  --workers 6

echo "=== [Export] Exporting & Verifying Opset-17 melos-pitch-formant.onnx ==="
"$PY_BIN" -m melos_neural.export_onnx \
  --s1-ckpt "" \
  --s2-ckpt "${PROJ_DIR}/checkpoints_v040/pitch_formant/best.pt" \
  --s3-ckpt "" \
  --out-dir "${PROJ_DIR}/exports_v040_pf"

sha256sum "${PROJ_DIR}/exports_v040_pf/melos-pitch-formant.onnx"
echo "=== SCHEME 2 PITCH-FORMANT TRAINING & ONNX EXPORT COMPLETED SUCCESSFULLY ==="
