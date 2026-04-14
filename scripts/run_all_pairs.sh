#!/usr/bin/env bash
# ============================================================
# run_all_pairs.sh  —  Reproduce Table II of the MOSAIC paper
# All 21 pairwise encoder combinations with MOSAIC
# ============================================================
set -e
CONFIG="configs/mosaic.yaml"
ENCODERS=("whisper" "xlsr" "mms" "wavlm" "wav2vec2" "xvector" "passt")
N=${#ENCODERS[@]}
for (( i=0; i<N; i++ )); do
  for (( j=i+1; j<N; j++ )); do
    E1="${ENCODERS[$i]}"; E2="${ENCODERS[$j]}"
    echo "========================================"
    echo "  Pair: ${E1} + ${E2}"
    echo "========================================"
    python train.py \
      --config "${CONFIG}" \
      --encoder1 "${E1}" \
      --encoder2 "${E2}" \
      --output_dir "checkpoints/fusion/${E1}_${E2}"
  done
done
echo "All 21 pairwise fusion runs complete."
