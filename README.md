# CloudMind AI

**Intelligent infrastructure observability and multivariate anomaly detection**

Academic Machine Learning / Deep Learning project — M2 Big Data & Cloud Computing

CloudMind AI combines a reproducible time-series anomaly-detection benchmark with a real-time host-monitoring application. The benchmark uses the public Server Machine Dataset (SMD), while the live application learns a separate model from named CPU, memory, disk and network metrics.

## Highlights

- Three independently trained detectors on 28 SMD machines (84 evaluations), plus a deterministic, non-learned baseline (28 additional evaluations).
- Chronological train/calibration split; no test labels in training or threshold calibration.
- Streamlit dashboard: resource metrics, anomaly scores, feature contributions, alert history and CSV export.
- FastAPI live service, separate from the scientific benchmark.
- Two-container Docker Compose demo: read-only benchmark API and replay dashboard.
- Public cloud demo designed for Streamlit Community Cloud; no private machine metrics or load tests are exposed.

## Results — complete SMD benchmark

Macro averages on 28 machines. The three original detectors were evaluated on Windows / Python 3.11 / PyTorch CPU. The v1.3 baseline was independently evaluated on the same SMD files (all 84 SHA-256 fingerprints verified), using the identical chronological split, normalization and P99 calibration. Values are not adjusted unless explicitly stated.

| Model | Precision | Recall | F1 raw | Average precision | F1 point-adjusted | Training time per machine |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.2311 | 0.4116 | 0.1951 | 0.3239 | 0.3740 | 0.134 s |
| Dense AE | 0.2715 | 0.5658 | 0.2118 | 0.4742 | **0.3802** | 1.025 s |
| LSTM AE | 0.2504 | **0.6052** | 0.2105 | **0.4789** | 0.3352 | 2.507 s |
| Baseline (mean squared standardized values) | 0.2632 | 0.5796 | **0.2201** | 0.4700 | 0.3464 | Not applicable |

The autoencoders achieved higher average precision than Isolation Forest in this experiment. Compared with the simple baseline, their average precision is only slightly higher and their raw F1 is lower: an advantage of deep learning over the simple baseline has not been established. Raw F1 remains low across methods; false-positive rates average 13.4% (IF), 17.5% (Dense AE), 23.4% (LSTM AE) and 20.3% (baseline). The calibration threshold does not necessarily transfer to a shifted test distribution. Point-adjusted F1 is secondary and may overestimate detection quality. These results are not a claim of statistical superiority or production readiness.

![Comparison of the three originally trained detectors](public_results/full/figures/model_comparison.png)

The figure above preserves the original three-detector benchmark. The updated dashboard compares all four methods.

See [original results](public_results/full/results.csv), [original summary](public_results/full/summary.csv), [baseline results](public_results/full/baseline/results.csv), [baseline summary](public_results/full/baseline/summary.csv), [protocol config](public_results/full/config.json) and [data manifest](public_results/full/data_manifest.json). The 84 original score traces remain unchanged; the baseline adds 28 metric evaluations, not a fourth trained model. The read-only Docker API exposes the baseline separately at `/v1/benchmark/baseline/results` and `/v1/benchmark/baseline/summary`.

Reproduce the baseline from the original SMD data (folder or ZIP), with the ML requirements installed:

```bash
python -m cloudmind.baseline --data path/to/ServerMachineDataset
```

The script checks the raw data fingerprints before evaluating; test labels are used only to compute metrics.

## Architecture

```mermaid
flowchart TD
    subgraph Research["Scientific evaluation"]
      SMD["Public SMD: 28 machines, 38 dimensions"] --> PRE["Causal windows + normalization"]
      PRE --> MODELS["Isolation Forest / Dense AE / LSTM AE / simple baseline"]
      MODELS --> RESULTS["Recorded scores, metrics, figures"]
    end
    subgraph Live["Local monitoring — user's Windows/Linux host"]
      HOST["psutil: CPU, RAM, disk I/O, network I/O"] --> AE["Separate calibrated dense autoencoder"]
      AE --> API["FastAPI live service (loopback only)"]
      API --> DASH["Streamlit monitoring dashboard"]
    end
    subgraph Docker["Docker Compose — replay"]
      RESULTS --> RAPI["Read-only benchmark API"]
      RAPI --> REPLAY["Replay dashboard"]
    end
    RESULTS --> CLOUD["Public Streamlit Community Cloud replay"]
```

**Live and replay are different modes.** Real-time cloud monitoring was demonstrated on GitHub Codespaces. The public app presents recorded experimental results; it does not monitor the user's laptop or claim to monitor a cloud VM.

## Run the Docker demo

```bash
docker compose up -d --build
docker compose ps
```

- Dashboard: http://127.0.0.1:8502
- Read-only API: http://127.0.0.1:8766/docs

Stop containers with `docker compose down`. Docker images contain only replay data and public benchmark results; no CPU load endpoint is exposed. The containers do not monitor the Windows host.

## Run local live monitoring on Windows

Python 3.11 required; Docker is not needed for live monitoring.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\START_L1.ps1 -Mode full
powershell -NoProfile -ExecutionPolicy Bypass -File .\START_L2.ps1
```

Dashboard at http://127.0.0.1:8501, live API at http://127.0.0.1:8765/docs. The public repository defaults to replay; START_L2 explicitly selects local live mode.

L1 downloads the public SMD dataset from its official repository. A separate Python environment is created automatically. If source file downloads fail, retrieve the official archive of OmniAnomaly and extract ServerMachineDataset into data/.

For details, read [the scientific protocol](SCIENTIFIC_PROTOCOL.md) and [the live guide](LIVE_GUIDE.md).

## Deploy public replay to Streamlit Community Cloud

Create an app from this public GitHub repository: branch `main`, file `dashboard.py`, Python 3.11 or 3.12 if available. The lightweight root `requirements.txt` intentionally excludes PyTorch and live API dependencies. The `PUBLIC_DEMO` marker selects read-only replay by default. No API keys required.

## Repository structure

- `cloudmind/` — data, models, metrics, full benchmark, live monitoring, API and public read-only API
- `dashboard.py` — Streamlit application
- `tests/`, `tests_live/` — 13 scientific + 4 live automated tests
- `public_results/full/` — 84 original detector evaluations, 28 baseline evaluations, scores and reproducibility metadata
- `reference_results/pilot/` — three-machine pilot fallback
- `Dockerfile`, `compose.yaml` — two-container demo
- `requirements_ml.txt`, `requirements_live.txt` — local training and monitoring dependencies
- `requirements.txt` — public replay dependencies

## Sources and academic integrity

- Su et al., *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network*, KDD 2019. [Official SMD repository](https://github.com/NetManAIOps/OmniAnomaly).
- Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022. [arXiv:2109.05257](https://arxiv.org/abs/2109.05257).
- [Dataset MIT license](DATASET_LICENSE.txt). Original SMD raw data are not included in this repository; replay contains derived scores and public benchmark annotations.
- AI-assisted development; actual experimental results were generated by the code on the student's computer. This is an academic prototype, not a production monitoring service.


## CloudMind AI v1.3 — Deployments

- Windows: real-time monitoring.
- Docker: SMD replay and benchmark API.
- Streamlit Cloud: public replay of 28 machines.
- GitHub Codespaces: remote Linux live monitoring.

Public demo: https://cloudmindai.streamlit.app

Cloud launcher: bash START_CLOUD.sh

Keep port 8501 private.
Codespaces is an on-demand demonstration environment.

### Live calibration correction (v1.3)

The independent live autoencoder now uses empirical minimum scaling factors of 10 CPU percentage points, 3 RAM percentage points, 2 MB/s disk and 1 MB/s network; its threshold has a minimum of 0.5. These values were selected after audit (not tuned on SMD). A Windows test reached 93.5% CPU, detected a CPU anomaly (peak score/threshold 17.70) and returned to normal. Some RAM anomalies persisted after the load; the last 179 samples over approximately three minutes contained no predicted anomaly. This is a limited functional demonstration, not a general performance guarantee. Live metrics and host-specific CSV files are not published. See [LIVE_GUIDE.md](LIVE_GUIDE.md).
