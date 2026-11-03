#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${1:-patchgto_iqn}"
DEVICE="${DEVICE:-cuda}"
case "$MODEL" in
  patchgto_iqn|aerogto_iqn) KIND=iqn ;;
  patchgto_qr|aerogto_qr) KIND=qr ;;
  *) echo 'Choose patchgto_iqn, patchgto_qr, aerogto_iqn or aerogto_qr.' >&2; exit 2 ;;
esac
CONFIG="configs/demo_${MODEL}.json"
OUT="outputs/demo_${MODEL}"
python "variants/${MODEL}/main_dp.py" --config "$CONFIG" --device "$DEVICE"
for SPLIT in cali test; do
  python "variants/${MODEL}/infer.py" --config "$CONFIG" --device "$DEVICE" \
    --split "$SPLIT" --checkpoint "${OUT}/nn/${MODEL}_1.nn" \
    --output-dir "${OUT}/${SPLIT}/output_npy"
done
for MODE in global block hybrid; do
  python "conformal/${KIND}.py" --model-label "$MODEL" \
    --cali_dir "${OUT}/cali" --test_dir "${OUT}/test" \
    --alpha 0.05 --mode "$MODE" --block_shape 5,5,5 \
    --min_scores 50 --out_root "${OUT}/conformal"
done
