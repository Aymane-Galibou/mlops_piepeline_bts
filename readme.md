# Flight Arrival Delay Prediction — End-to-End MLOps Pipeline

An end-to-end, containerized MLOps system for predicting flight arrival delays (`ARR_DEL15`). The project orchestrates data ingestion, data versioning, model training, experiment tracking, model registry promotion, and real-time inference using **Snowflake**, **Apache Airflow**, **DVC (Google Drive)**, **MLflow**, **LightGBM**, and **FastAPI**.

---

## 1. System Architecture & Service Connectivity

All components run inside Docker containers connected over a shared bridge network (`mlops_net`), allowing services to communicate reliably via container service names rather than host-bound ports.

```text
┌───────────────────┐        ┌───────────────────────────────────────────┐
│     Snowflake     │───────▶│              Apache Airflow               │
│  (Data Warehouse) │        │  - Data ingestion & monthly chunking      │
└───────────────────┘        │  - DVC pull / push (Google Drive)         │
                             │  - Automated model retraining             │
                             └──────────┬───────────────────────┬────────┘
                                        │                       │
                           DVC Remote   │                       │ HTTP Tracking &
                        (Google Drive)  ▼                       ▼ Proxied Artifacts
                             ┌───────────────────┐   ┌───────────────────┐
                             │   Google Drive    │   │   MLflow Server   │
                             │ (dvcstore/ blobs) │   │ (mlflow:5000)     │
                             └───────────────────┘   │ - SQLite Backend  │
                                                     │ - /artifacts      │
                                                     │ - @candidate alias│
                                                     └─────────┬─────────┘
                                                               │
                                              Loads model via  │
                                              models:/...@candidate
                                                               ▼
                                                     ┌───────────────────┐
                                                     │   FastAPI App     │
                                                     │ (serving:8000)    │
                                                     │ - LightGBM Infer. │
                                                     └───────────────────┘
```

### How Services Connect
* **Shared Network (`mlops_net`):** All Docker Compose stacks attach to the `mlops_net` bridge network.
* **Airflow $\rightarrow$ Snowflake:** Connects using key-pair authentication (`secrets/rsa_key.p8`) to extract flight data into local monthly Parquet chunks (`chunks_4y`).
* **Airflow $\rightarrow$ Google Drive (DVC):** Authenticates headlessly via a Google Cloud Service Account (`secrets/gdrive-sa.json`) to version and sync datasets (`dvc pull` / `dvc push`).
* **Airflow $\rightarrow$ MLflow (`http://mlflow:5000`):** Logs metrics, parameters, and LightGBM model artifacts. Artifacts are uploaded over HTTP via MLflow's proxied artifact store (`mlflow-artifacts:/` with `--serve-artifacts` and `--artifacts-destination /artifacts`), avoiding cross-container filesystem permission issues. Newly trained models are registered and assigned the `@candidate` alias.
* **FastAPI Serving $\rightarrow$ MLflow (`http://mlflow:5000`):** On startup, the serving container waits for `mlflow` to pass its health check, then downloads the active model version referenced by `models:/lightgbm_model@candidate` over HTTP.

---

## 2. Project & File Structure

```text
mlops_piepeline_bts/
├── pyproject.toml                  # Project metadata & dependencies (core + [training] extra)
├── .dvc/                           # DVC configuration & local remote credentials
├── secrets/                        # [NOT IN GIT] Mounted into Airflow at /opt/airflow/project/secrets
│   ├── gdrive-sa.json              # Google Service Account key for DVC remote
│   └── rsa_key.p8                  # Snowflake private key for warehouse ingestion
├── mlflow/
│   └── docker-compose.yml          # MLflow v3.14.0 server (SQLite store + proxied /artifacts)
├── airflow/
│   └── dags/
│       ├── setup_dvc_remote_once.py # One-time bootstrap DAG to configure DVC Google Drive remote
│       └── ...                     # Ingestion, DVC sync, and retraining DAGs
└── src/
    ├── pipeline/                   # Training, feature engineering & static configuration
    │   ├── static_data.py          # Model name, feature lists, categorical columns
    │   ├── build_categories.py     # Category mapping & inference-time alignment utilities
    │   └── model.py                # LightGBM training, evaluation, MLflow logging & @candidate aliasing
    └── serving/                    # Inference service
        ├── Dockerfile              # python:3.11-slim + libgomp1 + .[training] dependencies
        ├── docker-compose.yml      # Includes mlflow stack & launches serving_container on :8000
        ├── validation.py           # Pydantic input schema (LightGbmInput)
        └── main.py                 # FastAPI app (/welcome, /health/{id}, /predict/)
```

---

## 3. Data Versioning Strategy (DVC + Local Git Coherence)

In this project, **Git is used strictly as a local state ledger to keep code commits synchronized with DVC data states—we intentionally do not push code to a remote GitHub repository.**

### Why This Design?
* **Coherence Between Code & Data:** Every time DVC tracks or updates a dataset (`.dvc` pointer files), committing that `.dvc` change locally in Git ties a specific Git commit hash to the exact state of the data stored in Google Drive.
* **Time-Travel Without a Remote Git Server:** By checking out a past local Git commit hash (`git checkout <commit-hash>`) and running `dvc checkout` / `dvc pull`, you can deterministically reproduce any historical dataset snapshot without needing a remote Git hosting provider.
* **Single Source of Truth for Heavy Artifacts:** Because datasets and model binaries are large, **the DVC Google Drive remote (`dvcstore`) is the remote that matters**, storing all versioned data blobs while Git stays lightweight and local.

---

## 4. Setup & Onboarding Guide (For Collaborators)

Because the entire stack is containerized, you only need to place the private secret files and environment variables in place before bringing up the containers.

### Step 1: Receive Private Files (Out-of-Band)
Obtain the following files privately from the project maintainer (never commit them to Git):
1. `secrets/gdrive-sa.json` — Google Cloud Service Account JSON key (must have **Editor** or **Viewer** permissions on the target Google Drive folder).
2. `secrets/rsa_key.p8` — Private key for Snowflake authentication.
3. `.env` — Environment variables for Airflow, Snowflake, DVC, and MLflow.

Place the keys inside the `secrets/` directory at the project root:
```bash
mkdir -p secrets
# Copy gdrive-sa.json and rsa_key.p8 into ./secrets/
```

### Step 2: Start MLflow & FastAPI Serving
From `src/serving/`, start both the MLflow server and the FastAPI serving container (the serving compose file automatically includes `../../mlflow/docker-compose.yml`):

```bash
cd src/serving
docker compose up -d --build
```

Verify the services:
* **MLflow UI:** `http://localhost:5000`
* **Serving Health Check:** `http://localhost:8000/health/1` (returns `"model_loaded": true` once a `@candidate` model is available in MLflow).

### Step 3: Start Airflow & Bootstrap DVC (One-Time Setup)
1. Start your Airflow stack so the project directory is mounted at `/opt/airflow/project` (including `/opt/airflow/project/secrets`).
2. Open the Airflow UI and trigger the **`setup_dvc_remote_once`** DAG **one time**.
   * `install_environment` verifies that `pyproject.toml` and core libraries (`lightgbm`, `sklearn`, `dvc`, etc.) are available.
   * `configure_gdrive_remote` initializes DVC (if needed) and binds the remote (`local_dev`) to the Google Drive `dvcstore` using `gdrive-sa.json`.
3. Pull the versioned dataset from Google Drive:
   ```bash
   dvc pull
   ```

---

## 5. End-to-End Execution Flow

1. **Data Ingestion & Versioning:** Airflow extracts monthly slices from Snowflake, updates the local Parquet store, tracks changes with `dvc add`, records a local Git commit to lock the `.dvc` metadata hash, and pushes data blobs to Google Drive (`dvc push`).
2. **Model Training & Registration:** Airflow runs the training pipeline (`src/pipeline/model.py`), which trains a LightGBM classifier on the active feature set, logs metrics and the model artifact to MLflow via proxied artifact storage (`mlflow-artifacts:/`), and assigns the `@candidate` alias to the newly registered model version.
3. **Model Serving:** Restarting `serving_container` (or deploying a new instance) automatically pulls `models:/lightgbm_model@candidate` from MLflow and serves real-time delay probability predictions at `POST http://localhost:8000/predict/`.

---

## 6. Key Endpoints & Troubleshooting

| Service | URL | Purpose |
| :--- | :--- | :--- |
| **MLflow Tracking & Registry** | `http://localhost:5000` | Inspect runs, metrics, artifacts, and `@candidate` model versions |
| **FastAPI Welcome** | `http://localhost:8000/welcome` | Confirms model load status and lists expected input features |
| **FastAPI Health** | `http://localhost:8000/health/1` | Returns `{"ok": true, "model_loaded": true, ...}` |
| **FastAPI Predict** | `POST http://localhost:8000/predict/` | Accepts a `LightGbmInput` JSON payload and returns delay probability |

### Common Notes
* **New MLflow Experiments:** Always ensure experiments are created while `--serve-artifacts` and `--artifacts-destination /artifacts` are active on the MLflow server so their `artifact_location` resolves to `mlflow-artifacts:/` rather than a local container path.
* **System Libraries in Serving:** `src/serving/Dockerfile` installs `libgomp1` (OpenMP) alongside `.[training]`, which is required by `lightgbm` at runtime on `python:3.11-slim`.