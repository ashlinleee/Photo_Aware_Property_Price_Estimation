# PhotoValue — Photo-Aware Property Price Estimation (Case Study 6)

FastAPI + scikit-learn + OpenCV app that checks whether listing-photo scores (brightness, edge density, clutter, colourfulness, sharpness) make Ames Housing price models more accurate. The app includes a dashboard, a price estimator and a photo lab.

## Quick start
```bash
pip install -r requirements-dev.txt
python -m app.train          # ~3 min, seed 42 -> artifacts/ (results.json, models, CV index)
uvicorn app.api:app --port 8000   # open http://localhost:8000
pytest -q
```
Docker: `docker compose up --build` (the image retrains during the build so the models match its scikit-learn version).
Render: push the repo, then add `render.yaml` as a Blueprint (Docker runtime, health check `/api/health`). Railway, Fly.io and Cloud Run can also run this Dockerfile; they pass in `$PORT`.

## Layout
| Path | Purpose |
|---|---|
| `app/cv_features.py` | Pixels → RGB/HSV/gray → photo scores, colour histogram + gradient texture descriptor, 4 similarity measures, k-NN label |
| `app/train.py` | All experiments: scaling, interactions/polynomial, photo gain (2 linkages), Lasso/ElasticNet/RF selection, CV grid; trains deployed models |
| `app/api.py` | `/api/health`, `/api/results`, `/api/meta`, `POST /api/analyze-photo`, `POST /api/predict` (multipart: `features` JSON + optional `exterior`/`interior`) |
| `frontend/` | Static dashboard (Chart.js) served at `/` |
| `REPORT.md` | Integrated report (~1500 words) |

## Photo ↔ house linkage
The photos come from a separate Roboflow set and are **not** linked to Ames rows. Two seeded linkages are used: **random** (an honest null test) and **aligned** (a simulated portal where better homes get better-looking photos). The deployed photo-aware estimator is trained under aligned linkage so it responds to photo quality; this is a demo assumption, since the evaluation shows photos add no real accuracy. See REPORT.md.

`dataset/web_photos/` holds 71 real-world photos (Wikimedia Commons, OLX listings and live-app test photos; sources in `CREDITS.csv`). They are used only to train and validate the interior/exterior classifier, which reaches 87% on held-out web photos.

## Push to GitHub
```bash
git init && git add . && git commit -m "Photo-aware property price estimation"
git branch -M main
git remote add origin https://github.com/<your-username>/photo-aware-price.git
git push -u origin main
```
Create the empty repository on github.com first (no README, no .gitignore). GitHub Actions (`.github/workflows/ci.yml`) then retrains and runs the tests on every push.

## Deploy on Render (free)
1. Sign in at render.com with GitHub → **New → Blueprint** → choose the repository.
2. Render reads `render.yaml`, builds the Dockerfile (about 5 min, including training) and gives you a `https://photo-aware-price.onrender.com` URL.
3. Health check: `/api/health`. The free plan sleeps after 15 min idle, so the first request after that takes about 30 s.

Other Docker hosts (Railway, Fly.io, Google Cloud Run) can run the same Dockerfile, which uses the `$PORT` they set.

## Deploy on Streamlit Community Cloud (free, recommended)
Local: `streamlit run streamlit_app.py` → http://localhost:8501
1. Push the repository to GitHub, including `artifacts/`, `dataset/` and `.streamlit/`.
2. Go to share.streamlit.io → **Create app** → choose the repository, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python **3.12**, then click **Deploy**.
If the saved models don't match the cloud's scikit-learn version, the app retrains once on first start (about 3 minutes), then loads instantly.

## Notebooks
`notebooks/01…10` walk through EDA & leakage audit, preprocessing, scaling, polynomial/interaction features,
computer vision (colour spaces, Canny, contrast, LBP), image feature extraction & multi-photo aggregation,
Lasso/ElasticNet/RF selection, model training, photo-vs-tabular evaluation and explainability.

## Experiment tracking & data versioning
- **MLflow:** `python -m app.train` logs every experiment as nested runs (params, RMSE/MAE/R², artifacts) and registers
  the deployed pipelines as `photo-aware-price-base` / `photo-aware-price-photo` in the Model Registry, moving the
  `@champion` alias to the new version.
  - Local (default): tracking store `sqlite:///mlflow.db` → `make mlflow-ui` → http://localhost:5000
  - Server: `docker compose up mlflow` (or `make mlflow-server`), then
    `MLFLOW_TRACKING_URI=http://localhost:5000 python -m app.train`
  - Serve from the registry: `MODEL_SOURCE=mlflow uvicorn app.api:app` loads `models:/photo-aware-price-*@champion`
    instead of `artifacts/*.joblib` (default `MODEL_SOURCE=local`, used by Streamlit Cloud).
  - Hosted (e.g. DagsHub / Databricks): set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.
- **DVC:** `dvc.yaml` defines the `train` stage; `dvc.lock` pins the hashes of `dataset/`, code and artifacts. `dvc status` shows whether data or code changed; `dvc repro` retrains.
