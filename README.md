<div align="center">
🔴 CrimeScope AI
Real-Time Urban Crime Intelligence & Predictive Policing Platform
Kafka → Spark Structured Streaming → HDFS/Hive (Medallion) → XGBoost / LightGBM / CatBoost / LSTM → Streamlit
![Python](https://img.shields.io/badge/python-3.10-blue?logo=python&logoColor=white)
![Spark](https://img.shields.io/badge/Apache%20Spark-3.4-E25A1C?logo=apachespark&logoColor=white)
![Kafka](https://img.shields.io/badge/Apache%20Kafka-7.4-231F20?logo=apachekafka&logoColor=white)
![Hadoop](https://img.shields.io/badge/Hadoop%20HDFS-3.2-66CCFF?logo=apachehadoop&logoColor=black)
![Hive](https://img.shields.io/badge/Apache%20Hive-2.3-FDEE21?logo=apachehive&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-live%20dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker%20Compose-8%20services-2496ED?logo=docker&logoColor=white)
</div>
---
CrimeScope AI turns Chicago's public crime dataset (~7 million records, 2001–present) from a static archive into a live operational pipeline. It streams incoming crime events in real time, lands them through a proper Bronze → Silver → Gold medallion architecture on HDFS/Hive, and scores every event with a real trained ML model — not a placeholder — surfacing it all on a live dashboard.
> 📦 Dataset: [Crimes — 2001 to Present (Kaggle)](https://www.kaggle.com/datasets/utkarshx27/crimes-2001-to-present)
---
Table of Contents
Problem Statement
What's Actually Being Predicted
Architecture
Medallion Data Flow
Tech Stack
Project Structure
Getting Started
Running the Pipeline
Dashboard Tour
Model Performance
Known Limitations
Documentation
License
---
Problem Statement
Police departments generate massive volumes of crime data, but it's typically used only retrospectively — for filing reports and after-the-fact review — rather than proactively, to flag risk in real time or guide patrol allocation. There's no live signal telling a dispatcher which incoming incident is likely to escalate, or which district is trending toward a spike over the next few days.
CrimeScope AI closes that gap: it ingests crime events as a continuous stream, stores them through a governed batch + streaming architecture, and converts raw incident data into two actionable predictions — a per-event violence risk score and a district-level short-term crime forecast — served live.
What's Actually Being Predicted
Two distinct problems, two distinct models — because they answer different operational questions.
	XGBoost / LightGBM / CatBoost	LSTM
Question	Is this specific incoming event likely violent?	Is this district trending toward more crime?
Type	Binary classification	Time-series forecasting
Target	`is_violent` (HOMICIDE, ASSAULT, ROBBERY, BATTERY, KIDNAPPING, CRIM SEXUAL ASSAULT, WEAPONS VIOLATION → 1, else 0)	Next day's crime count, per district
Input	Lat/Lon, District/Beat/Ward/Community Area, Hour, Day of Week, Month, Location Description (target-encoded), distance to nearest crime hotspot	Preceding 14 days of daily crime counts for that district
Granularity	Single event	District, aggregated over time
Crime type, FBI code, and arrest status are deliberately excluded as model inputs — using them would mean predicting the label from a proxy of itself, or from information only known after the event, defeating the purpose of a genuinely predictive score.
Architecture
```
Chicago CSV (7M records)
        │
        ▼
┌────────────────────────────────────────────┐
│  KAFKA — producer_crimes.py                  │  host process, dual listeners
│  Publishes raw (unscored) events → topic      │  (localhost:9092 / kafka:29092)
│  'crime-events'                               │
└────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────┐
│  SPARK STRUCTURED STREAMING                   │  runs inside the `spark`
│  stream_processor.py                          │  container (docker network
│  Bronze → Silver → Gold, every 30s            │  DNS resolves namenode/hive)
└────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────┐
│  HDFS + HIVE (medallion)                      │  namenode + datanode +
│  crimescope_bronze / _silver / _gold          │  hive + hive-metastore-
│                                                │  postgresql
└────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────┐
│  ML LAYER                                     │
│  XGBoost · LightGBM · CatBoost  → risk score  │
│  LSTM                           → hotspot fc. │
│  SHAP                           → explainability│
└────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────┐
│  STREAMLIT DASHBOARD — dashboard/app.py       │
│  Live feed · Heatmap · Prediction · Analytics │
└────────────────────────────────────────────┘
```
8 Docker containers, all networked and verified end-to-end: `zk`, `kafka`, `namenode`, `datanode`, `hive-metastore-postgresql`, `hive`, `spark`, `spark-worker`.
Medallion Data Flow
Layer	Responsibility	Where
Bronze	Raw ingested events, untouched	`crimescope_bronze.crime_events_raw`
Silver	Basic cleaning only — null-drop, dedupe on `event_id`, timestamp parsing, coarse Chicago bounding-box check	`crimescope_silver.crime_events_clean`
Gold (features)	Advanced cleaning (IQR-based outlier removal on lat/lon) + feature engineering (cyclic hour/month encoding, hotspot distance, location-risk encoding)	`crimescope_gold.crime_events_features` → exported to `data/gold_export.csv`
Gold (serving)	ML-scored output, built from the Gold feature layer	`crime_risk_scores`, `hotspot_predictions`, `alert_log`, `district_daily_summary`
All model training scripts and the dashboard's analytics pages read from `data/gold_export.csv` (Gold layer) via a single shared resolver, `ml/paths.py`, with the raw CSV only used as an offline fallback — so training and the UI can never silently drift onto different data.
There is exactly one function in the entire codebase that produces a `risk_score` — `ml/predict.py::predict_event()`. Every caller (live dashboard feed, Kafka batch scorer, Spark Gold-layer writer, Hive batch loader) routes through it. No component computes a risk score with `random.uniform()`.
Tech Stack
Layer	Technology
Message queue	Apache Kafka
Stream processing	Apache Spark Structured Streaming
Distributed storage	HDFS
SQL-on-Hadoop	Apache Hive (Postgres-backed metastore)
ML — classification	XGBoost, LightGBM, CatBoost (compared side by side)
ML — time series	LSTM (TensorFlow/Keras), per-district scaling
Explainability	SHAP
Dashboard	Streamlit + Folium + Plotly
Orchestration	Docker Compose
Project Structure
```
CrimeScope/
├── docker-compose.yml       # 8-service stack: Kafka, HDFS, Hive, Spark
├── start_demo.sh            # One-command startup (--with-hive for full batch pipeline)
├── stop_demo.sh
├── requirements.txt
├── explore.py                # Initial EDA on the raw dataset
├── CHANGES.md / FIXES.md     # Full engineering changelog — see Documentation below
│
├── kafka/
│   └── producer_crimes.py    # Streams raw (unscored) events into Kafka
│
├── spark/
│   ├── stream_processor.py   # Kafka → Bronze → Silver → Gold, streaming
│   ├── hive_loader.py        # Full-history batch load through the same medallion layers
│   └── verify_hive.py        # Spark-SQL verification (bypasses Hive's flaky local-MR CLI)
│
├── hive/
│   ├── create_tables.sql     # Bronze/Silver/Gold + serving table DDL
│   └── upload_to_hdfs.sh
│
├── ml/
│   ├── paths.py               # Single source of truth for dataset path resolution
│   ├── feature_engineering.py # Shared feature encoders (hotspot distance, location risk)
│   ├── train_xgboost.py
│   ├── train_lightgbm.py
│   ├── train_catboost.py
│   ├── train_lstm.py          # Per-district scaling
│   └── predict.py             # THE single risk-scoring entry point
│
├── dashboard/
│   └── app.py                 # Streamlit app — 5 pages, 3-model comparison
│
└── plots/                     # SHAP + feature-importance charts
```
Getting Started
Prerequisites
Docker + Docker Compose
Python 3.10/3.11 (see note on `kafka-python` below)
~4GB free disk for Docker images, plus room for the dataset (~1.6GB CSV)
> **Note:** `kafka-python==2.0.2` has no official release for Python 3.12+. On a newer interpreter, swap in `kafka-python-ng` (same `import kafka`) or pin to Python 3.10/3.11.
Setup
```bash
git clone <this-repo>
cd CrimeScope

# Download the dataset from Kaggle and place it at:
#   data/Crimes_-_2001_to_Present.csv
# (ml/paths.py resolves this relative to the project root automatically)

chmod +x start_demo.sh stop_demo.sh
./start_demo.sh              # streaming path only: Docker + Kafka + Spark Streaming + dashboard
# or
./start_demo.sh --with-hive  # also runs the full Bronze/Silver/Gold batch pipeline
```
Running the Pipeline
`start_demo.sh` handles the full sequence automatically:
Creates/activates a Python venv, installs `requirements.txt`
Starts all 8 Docker containers
Trains XGBoost/LightGBM/LSTM if models aren't already saved
(`--with-hive` only) creates Hive databases, uploads the CSV to HDFS, runs the full medallion batch load, verifies row counts
Starts the Kafka producer and Spark Structured Streaming job (inside the `spark` container, so Docker-network hostnames resolve correctly)
Launches the Streamlit dashboard at `http://localhost:8501`
```bash
./stop_demo.sh   # tears down background jobs + Docker cleanly
```
Dashboard Tour
Page	What it shows
🔴 Live Dashboard	Real-time risk score trend, live event feed — toggle between synthetic Demo Mode and real Kafka Live Stream
🗺️ Crime Heatmap	Folium density heatmap of Chicago with CRITICAL-risk markers
🤖 ML Prediction	Single-event predictor (pick XGBoost / LightGBM / CatBoost / Compare All 3), LSTM 14-day forecast per district, SHAP explainability
📊 Data Analysis	Time patterns, crime types, yearly trends, district breakdown — over the full Gold-layer dataset
⚙️ System Status	Pipeline diagram, per-model load/training status and AUC, Docker container health
Model Performance
Round 1 (space + time features only) measured ROC-AUC 0.63 / accuracy 57% on the real dataset — a real, honestly-reported ceiling for how much signal raw lat/lon/time alone carries for violent-vs-not classification.
Round 2 adds genuinely new signal — location-type risk encoding, finer spatial granularity (beat/ward/community area), hotspot-distance features — and three models trained on an identical feature set for a fair comparison:
```bash
python ml/train_xgboost.py
python ml/train_lightgbm.py
python ml/train_catboost.py
```
Each writes its metrics to `ml/model_metrics.json`, and the dashboard's System Status page displays live AUC/accuracy per model. Run these against your own copy of the dataset and check that file for current numbers — this README intentionally doesn't hardcode a claimed score that could go stale.
Known Limitations
Documented honestly, not hidden:
The dashboard's live feed and analytics pages read `data/gold_export.csv` (a file-based Gold-layer extract) rather than a live Spark/Hive/JDBC connection. This is a legitimate, common pattern (the same thing a BI tool's "extract" mode does) and keeps training/dashboard data identical — but a fully live Streamlit → Hive query path is the natural next step.
The streaming path's "advanced cleaning" step uses a fixed bounding box rather than a true IQR outlier filter, since Structured Streaming has no cheap running-quantile primitive and a single micro-batch is too small to compute a meaningful IQR against. The batch layer remains the statistically rigorous source.
LSTM forecasts require the model to have seen enough history for that specific district; districts outside the trained set fall back to a documented heuristic rather than a silently wrong number.
Documentation
CHANGES.md — feature-level changelog across development rounds
FIXES.md — every identified issue, root cause, and exact fix, numbered and traceable to `# FIX (see FIXES.md #N)` comments in the code
License
No license file is currently included in this repository. If you intend to share this publicly, add a `LICENSE` file — MIT is a common permissive choice for portfolio/academic projects if you want others to freely reuse it, or you can mark it "All rights reserved" by default (which is the case with no license file present).
---
<div align="center">
Built as a Big Data Analytics project — CDAC ACTS Pune, PGCP-BDA
</div>
