# MLOps Playground — Architecture Diagrams

This document contains **Mermaid.js** diagrams that visualise the MLOps proof-of-concept architecture, data flows, and component interactions.

---

## Table of Contents

1. [High-Level MLOps Architecture](#1-high-level-mlops-architecture)
2. [DVC Pipeline Flow](#2-dvc-pipeline-flow)
3. [MLflow Experiment Tracking](#3-mlflow-experiment-tracking)
4. [Model Serving Architecture](#4-model-serving-architecture)
5. [Monitoring with Evidently AI](#5-monitoring-with-evidently-ai)
6. [End-to-End Data Flow](#6-end-to-end-data-flow)
7. [Development Workflow](#7-development-workflow)
8. [Docker Multi-Service Architecture](#8-docker-multi-service-architecture)

---

## 1. High-Level MLOps Architecture

The overall system is divided into three layers: **Development**, **Deployment**, and **Monitoring**.

```mermaid
graph TB
    %% ─── Styles ───
    classDef dev fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    classDef deploy fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    classDef monitor fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    classDef storage fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef orchest fill:#fce4ec,stroke:#c62828,stroke-width:2px

    subgraph DEV_Layer["1  Development Layer"]
        direction TB
        RAW[(Raw Data)]:::storage
        PP[Preprocessing<br/>src/data/preprocess.py]:::dev
        PROC[(Processed Data)]:::storage
        HP[Hyper-param Tuning<br/>configs/params.yaml]:::dev
        TRAIN[Model Training<br/>src/models/train.py]:::dev
        EVAL[Model Evaluation<br/>src/models/evaluate.py]:::dev
        MODEL[(Trained Model<br/>model.pkl)]:::storage

        RAW --> PP --> PROC
        PROC --> TRAIN
        HP --> TRAIN
        TRAIN --> MODEL
        TRAIN --> EVAL
        MODEL --> EVAL
    end

    subgraph TRACK_Layer["   Experiment Tracking (MLflow)  "]
        MLFLOW_UI[MLflow Tracking UI<br/>port 5000]:::dev
        MLFLOW_REG[MLflow Model Registry<br/>IrisRandomForest]:::dev
        MLFLOW_ART[Artifact Store<br/>metrics / plots / models]:::storage
    end

    subgraph DEPLOY_Layer["2  Deployment Layer"]
        direction TB
        API[FastAPI Application<br/>src/app/main.py<br/>port 8000]:::deploy
        DOCKER_IMG[Docker Image<br/>mlops-iris-api]:::deploy
        DC[Docker Compose<br/>api + mlflow]:::deploy
    end

    subgraph MON_Layer["3  Monitoring Layer"]
        direction TB
        EVI[Evidently AI<br/>monitoring/evidently_monitor.py]:::monitor
        REF[Reference Data<br/>training set]:::storage
        CURR[Current Data<br/>production data]:::storage
        DRIFT[Drift Reports<br/>HTML / JSON]:::monitor
        ALERT[Alert / Re-train<br/>decision]:::monitor

        REF --> EVI
        CURR --> EVI
        EVI --> DRIFT --> ALERT
    end

    %% ─── Cross-layer connections ───
    TRAIN -.->|logs metrics| MLFLOW_UI
    TRAIN -.->|register model| MLFLOW_REG
    EVAL -.->|logs artifacts| MLFLOW_ART
    MODEL -.->|deployed to| API
    API --> DOCKER_IMG --> DC
    DC -.->|exposes| MLFLOW_UI

    %% ─── Feedback loop ───
    ALERT -.->|trigger retraining| TRAIN
    CURR -.->|serves predictions| API


## 2. DVC Pipeline Flow

DVC tracks each stage of the ML pipeline — when data or code changes, it only re-runs the affected stages.

```mermaid
flowchart LR
    classDef raw fill:#ffccbc,stroke:#bf360c,stroke-width:2px
    classDef stage fill:#bbdefb,stroke:#1565c0,stroke-width:2px
    classDef output fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef metric fill:#fff9c4,stroke:#f57f17,stroke-width:2px
    classDef git fill:#e1bee7,stroke:#6a1b9a,stroke-width:2px

    RAW[data/raw/iris.csv]:::raw
    PREPROCESS["dvc stage: preprocess<br/>python src/data/preprocess.py"]:::stage
    TRAIN["dvc stage: train<br/>python src/models/train.py"]:::stage
    EVAL["dvc stage: evaluate<br/>python src/models/evaluate.py"]:::stage

    PROC[data/processed/<br/>processed_iris.csv]:::output
    TEST[data/processed/<br/>test_iris.csv]:::output
    MODEL[models/model.pkl]:::output
    REPORT[reports/eval.txt]:::metric
    METRICS[reports/metrics/<br/>plots]:::output

    GIT[(Git + DVC<br/>.dvc files)]:::git

    RAW -->|dvc add| GIT
    RAW --> PREPROCESS
    PREPROCESS --> PROC
    PROC --> TRAIN
    PARAMS[configs/params.yaml] -.->|dvc params| TRAIN
    TRAIN --> MODEL
    TRAIN --> TEST
    MODEL --> EVAL
    TEST --> EVAL
    EVAL --> REPORT
    EVAL --> METRICS

    PREPROCESS -.->|dvc repro| GIT
    TRAIN -.->|dvc repro| GIT
    EVAL -.->|dvc metrics diff| GIT
```

---

## 3. MLflow Experiment Tracking

Every training and evaluation run is logged to MLflow for full reproducibility.

```mermaid
flowchart TB
    classDef action fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    classDef log fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef store fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px

    subgraph TRAINING_RUN["MLflow Run (train.py)"]
        direction TB
        TRAIN_CODE[Training Code]:::action
        PARAMS[Parameters<br/>n_estimators, max_depth,<br/>n_train_samples...]:::log
        METRICS[Scalar Metrics<br/>validation_accuracy<br/>validation_f1_weighted]:::log
        MODEL_ART[Artifacts<br/>model.pkl]:::log
        TRAIN_CODE --> PARAMS
        TRAIN_CODE --> METRICS
        TRAIN_CODE --> MODEL_ART
    end

    subgraph EVAL_RUN["MLflow Run (evaluate.py — nested)"]
        direction TB
        EVAL_CODE[Evaluation Code]:::action
        TEST_METRICS[Test Metrics<br/>test_accuracy<br/>f1_weighted]:::log
        PLOTS[Plot Artifacts<br/>confusion_matrix.png<br/>feature_importance.png]:::log
        EVAL_CODE --> TEST_METRICS
        EVAL_CODE --> PLOTS
    end

    subgraph REGISTRY["MLflow Model Registry"]
        REG_MODEL[Registered Model<br/>IrisRandomForest<br/>v1, v2, v3...]:::store
        STAGES[Stages<br/>Staging / Production / Archived]:::store
    end

    TRAINING_RUN -->|log_model| REGISTRY
    EVAL_RUN -->|nested under| TRAINING_RUN
    REGISTRY --> STAGES

    UI[MLflow UI<br/>http://localhost:5000]:::action
    REGISTRY -.->|view in| UI
    TRAINING_RUN -.->|view in| UI
    EVAL_RUN -.->|view in| UI
```

---

## 4. Model Serving Architecture

FastAPI serves predictions, Docker containerizes the app, and Docker Compose orchestrates the stack.

```mermaid
flowchart LR
    classDef client fill:#e8eaf6,stroke:#283593,stroke-width:2px
    classDef api fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef infra fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef track fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px

    subgraph CLIENTS["External Clients"]
        USER[User / Application]:::client
        CURL[curl / HTTPie]:::client
        SWAGGER[Swagger UI<br/>/docs]:::client
    end

    subgraph API_SERVICE["FastAPI Service (port 8000)"]
        HEALTH[GET /health<br/>Health check]:::api
        INFO[GET /info<br/>Model metadata]:::api
        PREDICT[POST /predict<br/>Single prediction]:::api
        BATCH[POST /batch_predict<br/>Batch prediction]:::api
    end

    subgraph INFRA["Infrastructure"]
        DOCKER[Docker Container<br/>python:3.10-slim]:::infra
        MODEL_FILE[models/model.pkl<br/>(mounted volume)]:::infra
        CONFIG[configs/<br/>preprocess_config.json]:::infra
        DC[docker-compose.yml]:::infra
    end

    MLFLOW_SRV[MLflow Tracking<br/>port 5000]:::track

    USER --> HEALTH
    CURL --> PREDICT
    SWAGGER --> BATCH

    PREDICT --> MODEL_FILE
    BATCH --> MODEL_FILE
    INFO --> CONFIG

    API_SERVICE --> DOCKER
    DOCKER --> DC
    DC -.->|depends on| MLFLOW_SRV
```

---

## 5. Monitoring with Evidently AI

Evidently compares reference (training) data against current (production) data to detect drift.

```mermaid
flowchart TB
    classDef data fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    classDef process fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef output fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    classDef decision fill:#fff9c4,stroke:#f57f17,stroke-width:2px

    REF[Reference Data<br/>processed_iris.csv<br/>(training set)]:::data
    CURR[Current Data<br/>test_iris.csv / live data<br/>(production)]:::data

    subgraph EVI_REPORT["Evidently AI Report"]
        DQ[DataQualityPreset<br/>Missing values, types,<br/>distribution stats]:::process
        DD[DataDriftPreset<br/>PSI, Jensen-Shannon,<br/>feature drift]:::process
        TD[TargetDriftPreset<br/>Target variable drift]:::process
    end

    HTML[HTML Report<br/>drift_report.html]:::output
    JSON[JSON Report<br/>drift_report.json]:::output

    DECISION{Drift detected?}:::decision
    RETRAIN[Trigger re-training<br/>dvc repro]:::decision
    ALERT[Log alert / Notify team]:::decision

    REF --> DQ
    CURR --> DQ
    REF --> DD
    CURR --> DD
    REF --> TD
    CURR --> TD

    DQ --> HTML
    DD --> HTML
    TD --> HTML

    HTML --> DECISION
    JSON --> DECISION

    DECISION -->|Yes| RETRAIN
    DECISION -->|No| ALERT
```

---

## 6. End-to-End Data Flow

Follow the data from raw ingestion through training, deployment, and monitoring.

```mermaid
flowchart TB
    classDef ingest fill:#ffccbc,stroke:#bf360c,stroke-width:2px
    classDef proc fill:#bbdefb,stroke:#1565c0,stroke-width:2px
    classDef train fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef deploy fill:#d1c4e9,stroke:#4527a0,stroke-width:2px
    classDef monitor fill:#fff9c4,stroke:#f57f17,stroke-width:2px

    %% ── Ingest ──
    RAW[scripts/ingest_data.py<br/>Load Iris from sklearn]:::ingest
    CSV[data/raw/iris.csv<br/>150 samples, 5 columns]:::ingest

    %% ── Preprocess ──
    PP[src/data/preprocess.py<br/>Clean, encode, normalize]:::proc
    PROC_DATA[data/processed/<br/>processed_iris.csv]:::proc
    PP_CFG[configs/<br/>preprocess_config.json]:::proc

    %% ── Train ──
    TRN[src/models/train.py<br/>Random Forest + MLflow]:::train
    MODEL[models/model.pkl<br/>Trained classifier]:::train
    TEST[data/processed/<br/>test_iris.csv]:::train
    PARAMS[configs/params.yaml<br/>Hyper-parameters]:::train

    %% ── Evaluate ──
    EVAL[src/models/evaluate.py<br/>Metrics + plots]:::train
    REPORT[reports/eval.txt<br/>Accuracy, F1, etc.]:::train

    %% ── Deploy ──
    API[src/app/main.py<br/>FastAPI endpoints]:::deploy
    DOCKER[Dockerfile<br/>Container image]:::deploy
    COMPOSE[docker-compose.yml<br/>API + MLflow]:::deploy

    %% ── Monitor ──
    EVI[monitoring/evidently_monitor.py<br/>Drift detection]:::monitor
    HTML[reports/metrics/<br/>drift_report.html]:::monitor

    %% ── Flows ──
    RAW --> CSV
    CSV --> PP
    PP --> PROC_DATA
    PP --> PP_CFG

    PROC_DATA --> TRN
    PARAMS --> TRN
    TRN --> MODEL
    TRN --> TEST

    MODEL --> EVAL
    TEST --> EVAL
    EVAL --> REPORT

    MODEL --> API
    PP_CFG --> API
    API --> DOCKER
    DOCKER --> COMPOSE

    PROC_DATA --> EVI
    TEST --> EVI
    EVI --> HTML
    EVI -.->|trigger| TRN
```

---

## 7. Development Workflow

Typical workflow for a data scientist using this MLOps setup.

```mermaid
flowchart TB
    classDef action fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    classDef cmd fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef check fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px

    START([Start<br/>new experiment]):::action

    EDIT_CODE[Edit code or parameters<br/>src/models/train.py<br/>configs/params.yaml]:::action

    INGEST[python scripts/ingest_data.py<br/>Generate / refresh data]:::cmd

    DVC_REPRO[dvc repro<br/>Run entire pipeline]:::cmd

    CHECK_METRICS[dvc metrics diff<br/>Compare with previous runs]:::check

    MLFLOW_UI[mlflow ui<br/>Open http://localhost:5000]:::cmd
    VIEW_EXP[View experiment in MLflow<br/>Check metrics, params, artifacts]:::check

    DECISION{Good enough?}:::check

    API_TEST[uvicorn src.app.main:app<br/>Test API locally]:::cmd
    DOCKER_TEST[docker-compose up --build<br/>Test full stack]:::cmd
    MONITOR[python monitoring/evidently_monitor.py<br/>Generate drift report]:::cmd

    GIT_COMMIT[git add / git commit / git push<br/>dvc push<br/>Save & share results]:::cmd

    END([Experiment complete]):::action

    START --> EDIT_CODE
    EDIT_CODE --> INGEST
    INGEST --> DVC_REPRO
    DVC_REPRO --> CHECK_METRICS
    DVC_REPRO --> MLFLOW_UI
    MLFLOW_UI --> VIEW_EXP
    CHECK_METRICS --> DECISION
    VIEW_EXP --> DECISION

    DECISION -->|No — refine| EDIT_CODE
    DECISION -->|Yes — deploy| API_TEST
    API_TEST --> DOCKER_TEST
    DOCKER_TEST --> MONITOR
    MONITOR --> GIT_COMMIT
    GIT_COMMIT --> END
```

---

## 8. Docker Multi-Service Architecture

Docker Compose orchestrates two containers that communicate over a shared network.

```mermaid
flowchart TB
    classDef service fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef volume fill:#e1d5e7,stroke:#6a1b9a,stroke-width:2px
    classDef network fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef external fill:#e3f2fd,stroke:#1565c0,stroke-width:2px

    subgraph DOCKER_HOST["Docker Host"]
        subgraph NETWORK["mlops-network (bridge)"]:::network
            API_SVC["Service: api<br/>Image: mlops-iris-api:latest<br/>Port: 8000<br/>CMD: uvicorn src.app.main:app"]:::service
            MLFLOW_SVC["Service: mlflow<br/>Image: ghcr.io/mlflow/mlflow:v2.8.0<br/>Port: 5000<br/>CMD: mlflow server"]:::service
        end

        VOL_MODEL[Volume Bind<br/>./models/model.pkl<br/>-> /app/models/model.pkl]:::volume
        VOL_CONFIG[Volume Bind<br/>./configs/preprocess_config.json<br/>-> /app/configs/preprocess_config.json]:::volume
        VOL_MLRUNS[Volume Bind<br/>./mlruns<br/>-> /mlflow/mlruns]:::volume
    end

    BROWSER[Browser / curl<br/>http://localhost:8000]:::external
    MLFLOW_BROWSER[Browser<br/>http://localhost:5000]:::external

    API_SVC -->|reads from| VOL_MODEL
    API_SVC -->|reads from| VOL_CONFIG
    MLFLOW_SVC -->|writes to| VOL_MLRUNS

    API_SVC -.->|depends_on| MLFLOW_SVC
    API_SVC <-.->|MLFLOW_TRACKING_URI| MLFLOW_SVC

    BROWSER -.->|port 8000| API_SVC
    MLFLOW_BROWSER -.->|port 5000| MLFLOW_SVC

    HOST_FS[Host Filesystem<br/>models/ configs/ mlruns/]:::volume
    HOST_FS --- VOL_MODEL
    HOST_FS --- VOL_CONFIG
    HOST_FS --- VOL_MLRUNS
```

---

> ​Generated for [MLOps Playground PoC](README.md)
