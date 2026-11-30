#   ./run_local.sh            -> http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
export PYTHONPATH="$PWD/backend"
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
