#!/usr/bin/env bash
# Fetch the Ideogram 4.6 dev MLX 4-bit image-model weights (~9.0 GB) into models/.
#
# The weights are deliberately NOT committed to git. Run this once after
# cloning. It needs ~15 GB of free disk and a Python 3.13 venv with
# huggingface_hub installed (see README "Install").
#
# Weights are governed by the Ideogram 4.6 Non-Commercial Model Agreement —
# non-commercial, and commercial only under the agreement's revenue threshold.
# See NOTICE.
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="models/ideogram-4.6-dev-mlx-4bit"
REPO="Ouinche/Ideogram-4.6-dev-MLX-4bit"
# Only the image-model component is needed (~9.0 GB). The repo also carries an
# optional 5.4 GB magic-prompt/ (Qwen3-VL expansion) that this studio does not use.

if [ ! -x .venv-db/bin/hf ]; then
  echo "error: .venv-db/bin/hf not found. Create the venv first (see README Install):"
  echo "  /opt/homebrew/bin/python3.13 -m venv .venv-db"
  echo "  .venv-db/bin/pip install --upgrade pip"
  echo "  .venv-db/bin/pip install fastapi uvicorn python-multipart huggingface_hub"
  echo "  .venv-db/bin/pip install --no-deps packaging/vendor/mflux-src"
  exit 1
fi

FREE_GB=$(df -g . | awk 'NR==2 {print $4}')
if [ "${FREE_GB:-0}" -lt 15 ]; then
  echo "warning: only ${FREE_GB} GB free; this download needs ~9.7 GB plus headroom." >&2
  echo "Sweep caches first (see the disk-space-reclaim skill), then re-run." >&2
fi

echo "Downloading $REPO"
echo "          -> $DEST"
echo "(~9.0 GB, image-model only; HF_XET_HIGH_PERFORMANCE=1 for best throughput)"
echo

HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DOWNLOAD_TIMEOUT=600 \
  .venv-db/bin/hf download "$REPO" --local-dir "$DEST" --include "image-model/*"

# huggingface_hub leaves empty *.incomplete chunk husks behind; they are not
# part of the model and will confuse the loader if a run is interrupted.
find "$DEST" -name "*.incomplete" -delete 2>/dev/null || true

echo
echo "Done. Verify against the hub tree before first use:"
echo "  .venv-db/bin/python scripts/verify_weights.py"
echo
echo "Licensed under the Ideogram 4.6 Non-Commercial Model Agreement. See NOTICE."