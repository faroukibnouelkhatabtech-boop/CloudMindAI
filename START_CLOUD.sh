#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

export CLOUDMIND_MODE=live
export CLOUDMIND_API_URL=http://127.0.0.1:8765
export CLOUDMIND_ALLOW_LOAD="${CLOUDMIND_ALLOW_LOAD:-0}"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv /tmp/cloudmind-bootstrap
    /tmp/cloudmind-bootstrap/bin/pip install uv
    /tmp/cloudmind-bootstrap/bin/uv python install 3.11
    /tmp/cloudmind-bootstrap/bin/uv venv --python 3.11 --seed .venv
fi

if ! .venv/bin/python -c "import torch, streamlit, fastapi, psutil, sklearn"; then
    .venv/bin/python -m pip install -r requirements_ml.txt -r requirements_live.txt
    .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
fi

mkdir -p logs

.venv/bin/python -m uvicorn cloudmind.api:app --host 127.0.0.1 --port 8765 > logs/api-cloud.log 2>&1 &

API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT
sleep 5
curl -fsS "$CLOUDMIND_API_URL/health"
echo

.venv/bin/python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
