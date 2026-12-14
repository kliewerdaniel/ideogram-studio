#!/usr/bin/env bash
# Launch the Ideogram Studio (mflux backend + browser UI).
#
# Uses the DiffusionBear VENDORED mflux (.venv-db), the codebase that validated
# the Ouinche/Ideogram-4.6-dev-MLX-4bit checkpoint. The older felix-ab branch
# (.venv) produced blank images for this checkpoint and is not used.
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv-db/bin/python"

if [ ! -d .venv-db ]; then
  echo "venv missing — run:"
  echo "  /opt/homebrew/bin/python3.13 -m venv .venv-db"
  echo "  .venv-db/bin/pip install -r <DiffusionBear backend/requirements.txt>"
  echo "  .venv-db/bin/pip install --no-deps <packaging/vendor/mflux-src>"
  exit 1
fi

if [ ! -f models/ideogram-4.6-dev-mlx-4bit/transformer/config.json ] && [ ! -f models/ideogram-4.6-dev-mlx-4bit/image-model/transformer/config.json ]; then
  echo "model weights missing — run: ./scripts/fetch_weights.sh"
  exit 1
fi

if ! "$PY" -c "import mflux.models.ideogram4.variants.txt2img.ideogram46" 2>/dev/null; then
  echo "mflux does not include the vendored ideogram4 tree — install the DiffusionBear vendored build:"
  echo "  .venv-db/bin/pip install --no-deps packaging/vendor/mflux-src"
  exit 1
fi

PORT="${PORT:-8787}"
echo "Ideogram Studio → http://127.0.0.1:${PORT}"
exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port "$PORT" --app-dir backend
