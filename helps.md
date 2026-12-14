# Collaborator Handoff & Next Tasks

Welcome to the **Flight Arrival Delay Prediction** project! The local containerized pipeline (Snowflake, Airflow, DVC on Google Drive, MLflow, and FastAPI) is up and running.

Here is everything you need to set up on your side, along with the remaining tasks to connect the project with **GitHub Actions** and **Docker Hub**.

---

## 1. Local Setup (Google Drive & Secrets)

1. **Place the secret files I sent you:**
   Create a `secrets/` folder in the root of the project and put the two files inside it (never commit this folder to Git):
   * `secrets/gdrive-sa.json` (the JSON file sent via WhatsApp for Google Drive DVC access)
   * `secrets/rsa_key.p8` (the private key for Snowflake)
2. **Add your `.env` file:**
   Place the `.env` file in the project root with your Airflow, Snowflake, and MLflow configuration.
3. **Bootstrap the DVC Google Drive connection:**
   * Start the containers (`docker compose up -d`).
   * Open the Airflow UI and trigger the **`setup_dvc_remote_once`** DAG one time. This automatically links DVC to the Google Drive remote using `secrets/gdrive-sa.json`.

---

## 2. Your Tasks (CI/CD & Docker Hub Integration)

### Task 1: Switch the Serving Container to Use the Docker Hub Image
Right now, `src/serving/docker-compose.yml` builds the FastAPI serving image locally from `src/serving/Dockerfile`.
* Update `src/serving/docker-compose.yml` so the `serving` service pulls the pre-built image from **Docker Hub** (e.g., `image: <your-dockerhub-username>/flight-delay-serving:latest`) instead of building locally.
* That way, whenever GitHub Actions builds and pushes a new image to Docker Hub, you only need to run `docker compose pull serving && docker compose up -d serving` to get the latest version.

### Task 2: Add Automated Tests to the GitHub Actions CI Pipeline
Add a test job in the GitHub Actions workflow so tests run automatically before building and pushing the Docker image:
* **API & Schema Tests (`pytest`):** Test the FastAPI endpoints (`/welcome`, `/health/1`, and `/predict/` using `fastapi.testclient.TestClient`) and validate `LightGbmInput` payloads with valid and invalid inputs.
* **Feature & Category Alignment Tests:** Add unit tests for `build_categories.py` and data preprocessing to ensure categorical columns align properly before inference.
* **Docker Build Smoke Test:** Verify that the serving container builds cleanly and imports `lightgbm` and `mlflow` without missing system libraries (`libgomp1`).

---

## 3. Checklist: Don't Forget These Details for GitHub Actions

To make sure the CI pipeline runs smoothly from end to end, double-check these items:

1. **GitHub Repository Secrets:**
   Add the following secrets in **GitHub Repository $\rightarrow$ Settings $\rightarrow$ Secrets and variables $\rightarrow$ Actions**:
   * `DOCKERHUB_USERNAME` — Your Docker Hub username
   * `DOCKERHUB_TOKEN` — A Docker Hub Access Token (with Read & Write permissions)
   * *(Optional, if CI pulls data/models during tests)* `GDRIVE_CREDENTIALS_DATA` — The raw JSON content of `gdrive-sa.json`
2. **Docker Build Context:**
   Make sure the GitHub Actions `docker/build-push-action` uses the **repository root (`.`)** as the `context` and `src/serving/Dockerfile` as the `file`, because the Dockerfile copies `pyproject.toml` and `src/` from the root.
3. **Image Tagging:**
   Tag images with both `:latest` and `${{ github.sha }}` in the workflow so you can always trace a running container back to the exact Git commit.
4. **Ignore Secrets in `.dockerignore` & `.gitignore`:**
   Confirm that `secrets/`, `.env`, and `.venv/` are listed in both `.gitignore` and `.dockerignore` so private keys never leak into Git or the public Docker Hub image.