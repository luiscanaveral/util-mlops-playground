# MLOps Playground — Proof of Concept

A complete end-to-end **MLOps** proof-of-concept following the concepts from ["Machine Learning Operations (MLOps) For Beginners"](https://towardsdatascience.com/machine-learning-operations-mlops-for-beginners-a5686bfe02b2/) by Prasad Mahamulkar. Uses the **Iris dataset** with a **Random Forest classifier** to demonstrate the full ML lifecycle — from data versioning to production monitoring.

## Concepts Implemented

| Concept | Tool/Library | Description |
|---|---|---|
| **Data Versioning** | DVC | Track raw/processed data and pipeline stages in Git |
| **Experiment Tracking** | MLflow | Log metrics, parameters, artifacts; model registry |
| **Model Training** | scikit-learn | Random Forest classifier with hyper-parameter search |
| **Model Serving** | FastAPI | REST API with predict, batch_predict, health |
| **Containerization** | Docker | Reproducible environment for the API |
| **Orchestration** | Docker Compose | Multi-service: API + MLflow Tracking Server |
| **Monitoring** | Evidently AI | Data quality, data drift, and target drift reports |
| **Pipeline Orchestration** | Prefect | (Optional) End-to-end pipeline automation |

## Quick Start

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Ingest data
python scripts/ingest_data.py

# 3. Run the DVC pipeline (preprocess train evaluate)
dvc repro

# 4. Start MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# 5. Start the API
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Generate monitoring report
python monitoring/evidently_monitor.py
```

Or use Docker Compose for the full stack:
```bash
docker-compose up --build
```

## Step-by-Step Walkthrough

### 1. Data Ingestion
Generates the Iris dataset from scikit-learn and saves it as data/raw/iris.csv.

### 2. Data Versioning with DVC
DVC tracks datasets and pipeline stages. Run the pipeline with:
```bash
dvc repro
```
Compare results across pipeline runs:
```bash
dvc metrics diff
dvc params diff
```

### 3. Experiment Tracking with MLflow
Start the MLflow UI and open http://localhost:5000:
```bash
mlflow ui --host 0.0.0.0 --port 5000
```
Each training run logs parameters, metrics, artifacts, and registers models in the Model Registry.

### 4. Model Training & Evaluation
Train the model with hyper-parameter search:
```bash
python src/models/train.py --train data/processed/processed_iris.csv --model models/model.pkl --params configs/params.yaml --test-out data/processed/test_iris.csv
```
Evaluate the model:
```bash
python src/models/evaluate.py --model models/model.pkl --test data/processed/test_iris.csv --out reports/eval.txt
```

### 5. Model Serving with FastAPI
Start the API and visit http://localhost:8000/docs for Swagger UI:
```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Test prediction:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}"
```

### 6. Containerization with Docker
Build and run with Docker Compose:
```bash
docker build -t mlops-iris-api:latest .
docker-compose up --build
```
Access: API at http://localhost:8000, MLflow UI at http://localhost:5000

### 7. Production Monitoring with Evidently AI
Generate a drift report:
```bash
python monitoring/evidently_monitor.py --reference data/processed/processed_iris.csv --current data/processed/test_iris.csv --output reports/metrics/drift_report.html
```
Open reports/metrics/drift_report.html in a browser.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Root info |
| GET | /health | Health check |
| GET | /info | Model metadata |
| POST | /predict | Single prediction |
| POST | /batch_predict | Batch predictions |

## Next Steps

- Add CI/CD with GitHub Actions
- Deploy on Kubernetes for autoscaling
- Implement A/B testing for model versions
- Set up automated retraining on drift detection
- Add model explainability with SHAP/LIME

## References

- MLOps Overview (arXiv): https://arxiv.org/pdf/2205.02302
- DVC: https://dvc.org/doc
- MLflow: https://mlflow.org/docs/latest/index.html
- FastAPI: https://fastapi.tiangolo.com/tutorial/
- Docker: https://docs.docker.com/
- Evidently AI: https://docs.evidentlyai.com/
