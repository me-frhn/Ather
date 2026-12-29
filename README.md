# AETHER — Offline MPLS Operations Demo

A local demonstration of MPLS telemetry monitoring, predictive model outputs, API workflows, and an operator dashboard. The current end-to-end demo uses generated link telemetry and replays saved M2 predictions; it does not collect from physical routers.

## What runs today

```text
Local telemetry feeder ──> SQLite ──> FastAPI ──> Streamlit dashboard
Saved M2 model outputs ──┘
```

- **Backend:** FastAPI and SQLite, with topology, telemetry, prediction, alert, governance, and copilot endpoints.
- **Dashboard:** Streamlit operator UI. It can run in mock mode or connect to the local API.
- **Demo feeder:** Writes changing simulated link telemetry, cycles through six labeled fault types, keeps alert history, and replays saved M2 JSONL predictions.
- **M2:** Synthetic-data anomaly and five-minute fault-prediction models, with model artifacts and evaluation outputs in `M2-AI-ML/`.

The backend now has a loopback-only Ollama integration and local document retrieval over project runbooks and architecture notes. It uses SQLite alert/prediction context plus retrieved local passages in the prompt. If Ollama or its model is unavailable, the API returns a transparent local context fallback. Some backend ML endpoints are still placeholders. This is local RAG wiring, but the model weights are provisioned separately and the deployment still needs offline verification.

## Run on Windows

Requirements: Python 3.10 or newer on `PATH`. From this folder, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_live_demo.ps1
```

The script creates `.venv-backend` and `.venv-frontend`, installs their requirements, starts the API, dashboard, and telemetry feeder, and checks that the API and dashboard respond.

### Enable local LLM answers

Install [Ollama for Windows](https://ollama.com/download/windows), then provision the default local model once:

```powershell
ollama pull llama3.2:3b
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "llama3.2:3b"
.\run_live_demo.ps1
```

The 3B quantized model download is about 2 GB. If you need to keep model files off the system drive, set Ollama's `OLLAMA_MODELS` environment variable to a folder on a drive with enough space before starting Ollama. `GET /api/copilot/status` reports whether Ollama is reachable and the configured model is installed. The copilot service refuses non-loopback Ollama hosts, so it cannot forward prompts to a remote API.

The model pull needs internet once unless you provision the Ollama model store from an authorized offline bundle. At runtime, the app sends prompts only to `127.0.0.1`; retrieved passages come from the repository's local Markdown docs and live SQLite context.

- Dashboard: <http://127.0.0.1:8501>
- API health: <http://127.0.0.1:8000/health>
- API docs: <http://127.0.0.1:8000/docs>

The first run needs package access (or a populated local pip cache). After dependencies are installed, runtime services bind to localhost. Stop each service from its PowerShell window with Ctrl+C.

## Run on Linux / WSL

```bash
./run_live_demo.sh
```

The script creates local environments, installs dependencies, and starts the same three processes.

## Tests

Run each suite from its module directory so its local imports resolve correctly:

```powershell
Push-Location project_aether_backend
..\.venv-backend\Scripts\python.exe -m pip install pytest httpx
..\.venv-backend\Scripts\python.exe -m pytest -q
Pop-Location

Push-Location project_aether_frontend
..\.venv-frontend\Scripts\python.exe -m pytest -q
Pop-Location

Push-Location M2-AI-ML
..\.venv-frontend\Scripts\python.exe -m pip install numpy pandas scikit-learn joblib
..\.venv-frontend\Scripts\python.exe -m pytest -q
Pop-Location
```

## Project areas

- `project_aether_backend/` — API, database models, services, and endpoint tests.
- `project_aether_frontend/` — dashboard and UI tests.
- `integration/run_dynamic_demo.py` — local telemetry and saved-prediction feeder.
- `M2-AI-ML/` — synthetic data pipeline, trained artifacts, evaluations, and inference CLI.
- `ARCHITECTURE_AUDIT.md` — implementation scope, known gaps, and prior M2 evaluation notes.
- `LIVE_SIMULATION_GUIDE.md` — live demo operation and safe description of its scope.

## Next integration work

Physical or virtual router telemetry, validated model inference on incoming samples, bundled/managed model provisioning, calibrated live prediction endpoints, and offline deployment verification remain future work. Synthetic-data results should not be presented as production-network performance.
