#!/usr/bin/env bash
# ============================================================
# run_baselines.sh  —  Reproduce Table I of the MOSAIC paper
# All 7 encoders × 2 classifier heads (FCN, CNN)
# ============================================================
set -e
CONFIG="configs/mosaic.yaml"
ENCODERS=("whisper" "xlsr" "mms" "wavlm" "wav2vec2" "xvector" "passt")
for enc in "${ENCODERS[@]}"; do
  for mode in fcn cnn; do
    echo "========================================"
    echo "  Encoder: ${enc}  |  Mode: ${mode}"
    echo "========================================"
    python train.py \
      --config "${CONFIG}" \
      --encoder1 "${enc}" \
      --baseline_mode "${mode}" \
      --output_dir "checkpoints/baselines/${enc}_${mode}"
  done
done
echo "All baseline runs complete."
