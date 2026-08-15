# 🔴 CrimeScope AI

### Real-Time Urban Crime Intelligence & Predictive Risk Analytics Platform

> **CrimeScope AI** is an end-to-end Big Data and Machine Learning platform that ingests crime events through **Apache Kafka**, processes them using **Apache Spark Structured Streaming**, stores data across a **Bronze → Silver → Gold Medallion Architecture** using **HDFS + Hive**, applies Machine Learning models for crime-risk prediction, and presents the results through an interactive **Streamlit dashboard**.

<p align="center">

**Kafka → Spark → HDFS/Hive → ML → Streamlit**

</p>

---

## 📌 Project Overview

CrimeScope AI is designed to demonstrate how a modern data platform can transform large-scale and streaming crime data into actionable intelligence.

The system combines:

* 📡 **Real-time event streaming**
* ⚡ **Apache Spark Structured Streaming**
* 🗄️ **HDFS distributed storage**
* 🐝 **Apache Hive data warehousing**
* 🥉 **Bronze / Silver / Gold Medallion Architecture**
* 🤖 **Machine Learning-based risk prediction**
* 🗺️ **Geospatial crime visualization**
* 📊 **Interactive Streamlit analytics dashboard**
* 🐳 **Docker-based infrastructure**
* 🐍 **Python-based ML and data processing**

The project uses historical Chicago crime data for analytics and model development while also supporting simulated/live crime-event streaming through Kafka.

---

# 🏗️ Architecture

```text
                         ┌──────────────────────────┐
                         │   Chicago Crime Dataset  │
                         │   Historical / Batch Data│
                         └────────────┬─────────────┘
                                      │
                                      ▼
                              ┌──────────────┐
                              │    HDFS      │
                              │ Raw Dataset  │
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │    Hive      │
                              │    Bronze    │
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │    Silver    │
                              │ Basic Clean  │
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │     Gold     │
                              │ Features +   │
                              │ Outlier Clean│
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │ ML Training  │
                              │ XGBoost      │
                              │ LightGBM     │
                              │ CatBoost     │
                              │ LSTM         │
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │ Risk Scoring │
                              └──────┬───────┘
                                     │
                ┌────────────────────┴────────────────────┐
                │                                         │
                ▼                                         ▼
        ┌──────────────┐                         ┌────────────────┐
        │    Kafka     │                         │   Streamlit    │
        │ Crime Events │                         │   Dashboard    │
        └──────┬───────┘                         └───────┬────────┘
               │                                         │
               ▼                                         ▼
        ┌──────────────┐                         ┌────────────────┐
        │    Spark     │                         │ Heatmaps       │
        │ Structured   │                         │ Predictions    │
        │  Streaming   │                         │ Analytics      │
        └──────┬───────┘                         │ Live Feed      │
               │                                 └────────────────┘
               ▼
        ┌──────────────┐
        │ HDFS Bronze  │
        │ Silver / Gold│
        └──────────────┘
```

---

# 🔄 Data Pipeline

CrimeScope follows a **Lambda-style architecture**, combining batch processing for historical data with streaming processing for continuously arriving events.

### Batch Layer

```text
Historical CSV
     ↓
HDFS
     ↓
Bronze
     ↓
Silver
     ↓
Gold
     ↓
Feature Engineering
     ↓
ML Training
     ↓
Risk Prediction
```

### Streaming Layer

```text
Crime Event
     ↓
Kafka Producer
     ↓
Kafka Topic: crime-events
     ↓
Spark Structured Streaming
     ↓
Bronze
     ↓
Silver
     ↓
Gold Feature Layer
     ↓
ML Risk Scoring
     ↓
Alert / Dashboard
```

---

# 🥉 Medallion Architecture

The project implements a **Bronze → Silver → Gold** data architecture.

## Bronze Layer

The Bronze layer stores data as close as possible to its original form.

### Responsibilities

* Raw ingestion
* Schema preservation
* Ingestion timestamps
* Source tracking
* Partitioning by ingestion date

Example:

```text
crimescope_bronze.crime_events_raw
```

---

## 🥈 Silver Layer

The Silver layer performs basic data quality operations.

### Operations

* Null handling
* Duplicate removal
* Timestamp parsing
* Latitude/longitude validation
* Data type conversion
* Basic Chicago geographic boundary validation
* Violent-crime classification

Example:

```text
crimescope_silver.crime_events_clean
```

---

## 🥇 Gold Layer

The Gold layer contains analytics-ready and ML-ready data.

### Advanced processing

* Statistical outlier removal
* Feature engineering
* Temporal features
* Cyclic encoding
* Crime classification
* ML-ready feature preparation

Important engineered features include:

```text
hour
day_of_week
month
is_weekend
is_night
hour_sin
hour_cos
month_sin
month_cos
```

The Gold feature table is:

```text
crimescope_gold.crime_events_features
```

The project also exports the Gold dataset to:

```text
data/gold_export.csv
```

so the Python ML pipeline can train directly from the processed Gold layer.

---

# 📡 Real-Time Streaming

CrimeScope uses **Apache Kafka** as the event streaming platform.

The producer generates crime events containing information such as:

```text
event_id
case_number
timestamp
crime_type
description
location
latitude
longitude
district
beat
ward
community_area
arrest
domestic
city
source
```

Events are published to:

```text
crime-events
```

Kafka acts as the decoupled message layer between event generation and Spark processing.

---

# ⚡ Spark Structured Streaming

Apache Spark Structured Streaming consumes the Kafka topic and processes incoming crime events.

The streaming pipeline performs:

```text
Kafka
  ↓
JSON Parsing
  ↓
Bronze
  ↓
Silver Cleaning
  ↓
Gold Feature Engineering
  ↓
ML Risk Scoring
  ↓
Alert / Output
```

The streaming application performs:

* Kafka ingestion
* JSON parsing
* Schema enforcement
* Null filtering
* Deduplication
* Geographic validation
* Temporal feature extraction
* Cyclic feature engineering
* ML-based risk scoring
* Parquet output
* Checkpointing

Streaming checkpoints are maintained in HDFS to provide fault-tolerant processing.

---

# 🐝 Apache Hive

Hive is used as the SQL-based warehouse layer on top of the Hadoop ecosystem.

The project creates separate databases for the medallion layers:

```text
crimescope_bronze
crimescope_silver
crimescope_gold
```

This provides a clear separation between:

```text
Raw Data
    ↓
Clean Data
    ↓
Analytics / ML Data
```

Hive tables are stored using Parquet on HDFS.

---

# 🗄️ HDFS

HDFS provides distributed storage for the Big Data pipeline.

The project uses HDFS locations for:

```text
Bronze raw events
Silver cleaned events
Gold feature data
Gold risk scores
Alert logs
Spark checkpoints
```

Example:

```text
hdfs://namenode:9000/crimescope/
```

This demonstrates the separation between:

* Compute → Spark
* Storage → HDFS
* Warehouse → Hive
* Streaming → Kafka

---

# 🤖 Machine Learning

CrimeScope includes multiple Machine Learning models for crime-risk prediction.

### Models

| Model    | Purpose                                      |
| -------- | -------------------------------------------- |
| XGBoost  | Primary risk prediction model                |
| LightGBM | Gradient boosting comparison                 |
| CatBoost | Alternative boosting model                   |
| LSTM     | Sequential / temporal crime-pattern modeling |

The dashboard can compare predictions from multiple trained models.

---

# 🎯 Risk Prediction

The primary prediction task is to estimate the probability that a crime event belongs to a **violent/high-risk category**.

The prediction pipeline uses features such as:

```text
Latitude
Longitude
Hour
Day of Week
Month
District
Location Description
Weekend Indicator
Night Indicator
Temporal Features
Encoded Location Features
```

The model produces a risk score.

Example:

```text
Risk Score: 0.82
Risk Level: CRITICAL
```

Risk levels are categorized as:

```text
0.00 – 0.49  → MODERATE
0.50 – 0.74  → HIGH
0.75 – 1.00  → CRITICAL
```

---

# 🧠 Feature Engineering

The project performs several types of feature engineering.

### Temporal Features

```text
hour
day_of_week
month
year
```

### Behavioral Features

```text
is_weekend
is_night
is_violent
```

### Cyclic Encoding

Time is represented using sine/cosine transformations:

```text
hour_sin
hour_cos

month_sin
month_cos
```

This allows models to understand the cyclical nature of time.

For example:

```text
23:00 → 00:00
```

are treated as close points in the time cycle rather than being numerically far apart.

---

# 🗺️ Geospatial Analytics

CrimeScope generates interactive crime maps using **Folium**.

The system provides:

* Crime heatmaps
* High-risk event markers
* Geographic risk visualization
* Crime-type information
* Risk scores
* District information
* Live event indicators

Generated map:

```text
dashboard/heatmap.html
```

The map focuses on Chicago crime activity and highlights areas with higher concentrations of risk.

---

# 📊 Streamlit Dashboard

The Streamlit dashboard provides a unified interface for exploring the entire platform.

### Dashboard Sections

#### 🔴 Live Dashboard

Displays:

* Live crime events
* Total events
* Critical events
* Violent events
* Risk history
* Event feed
* Kafka status

Two modes are supported:

```text
Demo Mode
Kafka Live Stream
```

---

#### 🗺️ Crime Heatmap

Interactive geographic visualization of crime events and risk.

---

#### 🤖 ML Prediction

Allows crime-event risk prediction using trained models.

The dashboard can also compare predictions across available ML models.

---

#### 📊 Data Analysis

Provides historical crime analytics and visualizations.

Examples include:

* Crime trends
* Crime types
* Temporal patterns
* Violent vs non-violent crimes
* Geographic distributions

---

#### ⚙️ System Status

Provides visibility into the availability of:

* Kafka
* Spark
* ML models
* Data sources
* Streaming components

---

# 🐳 Docker Infrastructure

The Big Data infrastructure is containerized using Docker Compose.

The project uses containers for:

```text
ZooKeeper
Kafka
HDFS NameNode
HDFS DataNode
Hive Metastore PostgreSQL
Hive
Spark
Spark Worker
```

This makes it possible to reproduce the Big Data environment without manually installing every distributed-system component on the host machine.

---

# 📁 Project Structure

```text
CrimeScope/
│
├── dashboard/
│   ├── app.py
│   └── heatmap.html
│
├── data/
│   └── <datasets excluded from Git>
│
├── hive/
│   ├── create_tables.sql
│   └── upload_to_hdfs.sh
│
├── kafka/
│   └── producer_crimes.py
│
├── ml/
│   ├── feature_engineering.py
│   ├── generate_maps.py
│   ├── paths.py
│   ├── predict.py
│   ├── train_xgboost.py
│   ├── train_lightgbm.py
│   ├── train_catboost.py
│   ├── train_lstm.py
│   ├── lstm_hotspot.h5
│   └── lstm_scaler.pkl
│
├── plots/
│   ├── feature_importance.png
│   └── shap_importance.png
│
├── spark/
│   ├── stream_processor.py
│   ├── hive_loader.py
│   └── verify_hive.py
│
├── docker-compose.yml
├── requirements.txt
├── explore.py
├── start_demo.sh
├── stop_demo.sh
├── CHANGES.md
└── FIXES.md
```

---

# 🛠️ Technology Stack

| Category            | Technology                        |
| ------------------- | --------------------------------- |
| Programming         | Python                            |
| Big Data Processing | Apache Spark                      |
| Stream Processing   | Spark Structured Streaming        |
| Message Broker      | Apache Kafka                      |
| Distributed Storage | HDFS                              |
| Data Warehouse      | Apache Hive                       |
| Containerization    | Docker / Docker Compose           |
| ML                  | XGBoost, LightGBM, CatBoost, LSTM |
| Data Processing     | Pandas, NumPy                     |
| Visualization       | Plotly, Matplotlib, Folium        |
| Dashboard           | Streamlit                         |
| Data Format         | CSV, JSON, Parquet                |
| Version Control     | Git / GitHub                      |

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/Malleshsambu/CrimeScope_AI.git
cd CrimeScope_AI
```

---

## 2. Create Python Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

# 🐳 Start the Big Data Infrastructure

Start the Docker services:

```bash
docker compose up -d
```

Check running containers:

```bash
docker compose ps
```

You should see the project infrastructure including Kafka, HDFS, Hive and Spark services.

---

# ▶️ Run the Complete Demo

The project provides a startup script that automates the environment setup.

Make it executable:

```bash
chmod +x start_demo.sh
chmod +x stop_demo.sh
```

Start the demo:

```bash
./start_demo.sh
```

For the complete batch + Hive + streaming pipeline:

```bash
./start_demo.sh --with-hive
```

The `--with-hive` option executes the batch/medallion pipeline before starting the streaming components.

---

# 🌐 Access the Services

Once the environment is running:

| Service             | URL                   |
| ------------------- | --------------------- |
| Streamlit Dashboard | `http://<VM-IP>:8501` |
| Hadoop NameNode UI  | `http://<VM-IP>:9870` |
| Spark UI            | `http://<VM-IP>:8080` |

For a local installation, replace `<VM-IP>` with `localhost` where appropriate.

---

# 🔴 Start Streamlit Manually

If you want to run only the dashboard:

```bash
streamlit run dashboard/app.py
```

Or:

```bash
streamlit run dashboard/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0
```

---

# 📡 Run Kafka Producer Manually

```bash
python kafka/producer_crimes.py
```

The producer publishes crime events to:

```text
crime-events
```

---

# ⚡ Run Spark Streaming

The streaming processor can be submitted to the Spark environment using:

```bash
spark-submit spark/stream_processor.py
```

Inside the Dockerized environment:

```bash
docker exec spark spark-submit /crimescope/spark/stream_processor.py
```

---

# 🐝 Run the Hive Batch Pipeline

Create Hive tables:

```bash
docker exec hive hive -f /crimescope/hive/create_tables.sql
```

Upload data to HDFS:

```bash
bash hive/upload_to_hdfs.sh
```

Run the Spark/Hive loader:

```bash
docker exec spark spark-submit /crimescope/spark/hive_loader.py
```

Verify the Hive tables:

```bash
docker exec spark spark-submit /crimescope/spark/verify_hive.py
```

---

# 🤖 Train ML Models

The training scripts can be executed individually.

### XGBoost

```bash
python ml/train_xgboost.py
```

### LightGBM

```bash
python ml/train_lightgbm.py
```

### CatBoost

```bash
python ml/train_catboost.py
```

### LSTM

```bash
python ml/train_lstm.py
```

The training pipeline automatically prefers the processed:

```text
data/gold_export.csv
```

when it is available.

---

# 🧪 Data Exploration

Run:

```bash
python explore.py
```

This performs exploratory analysis and generates visualizations including:

* Crimes by hour
* Crime counts by year
* Top crime types
* Crime by day of week
* Violent vs non-violent ratio
* Violent vs non-violent hourly trends

Charts are saved in:

```text
plots/
```

---

# 🛑 Stop the Demo

To stop the complete environment:

```bash
./stop_demo.sh
```

Or:

```bash
docker compose down
```

---

# 🔐 Data & Security

Large datasets, virtual environments, logs and credentials are intentionally excluded from version control.

The repository ignores files such as:

```text
venv/
data/
logs/
token.txt
.env
__pycache__/
```

### Never commit:

```text
API keys
Passwords
GitHub tokens
AWS credentials
Database credentials
Private keys
Large raw datasets
```

---

# 📈 Key Engineering Concepts Demonstrated

CrimeScope AI demonstrates several concepts relevant to modern Data Engineering and Big Data roles:

### Data Engineering

* ETL / ELT
* Batch processing
* Stream processing
* Data validation
* Data cleaning
* Data partitioning
* Data lineage
* Medallion architecture

### Big Data

* HDFS
* Hive
* Apache Spark
* Spark SQL
* Spark Structured Streaming
* Parquet
* Distributed processing

### Streaming

* Kafka producers
* Kafka topics
* Event-driven architecture
* Micro-batch processing
* Checkpointing
* Fault tolerance

### Machine Learning

* Feature engineering
* Classification
* Gradient boosting
* Time-series modeling
* Model comparison
* Probability-based risk scoring

### Visualization

* Streamlit
* Plotly
* Folium
* Interactive heatmaps
* Real-time event monitoring

### DevOps / Infrastructure

* Docker
* Docker Compose
* Linux
* Shell scripting
* Git
* GitHub

---

# 🎯 Project Objectives

The main objectives of CrimeScope AI are to:

1. Process large-scale historical crime data.
2. Build a reliable batch data pipeline.
3. Implement real-time crime-event streaming.
4. Separate raw, cleaned and analytical data using Medallion Architecture.
5. Store distributed data using HDFS.
6. Query structured Big Data using Hive.
7. Process streaming events using Spark Structured Streaming.
8. Engineer features for Machine Learning.
9. Predict crime-risk levels using ML models.
10. Visualize crime patterns geographically.
11. Build an interactive real-time analytics dashboard.
12. Demonstrate an end-to-end Big Data architecture using containerized infrastructure.

---

# 💡 Why This Project?

Traditional crime analysis often relies on historical reports and static dashboards.

CrimeScope AI demonstrates a more modern architecture where:

```text
Historical Data
      +
Real-Time Events
      ↓
Big Data Processing
      ↓
Clean + Feature-Engineered Data
      ↓
Machine Learning
      ↓
Risk Scoring
      ↓
Interactive Intelligence Dashboard
```

The goal is to demonstrate how data engineering, streaming systems and machine learning can work together in a single end-to-end platform.

---

# 🧑‍💻 Skills Demonstrated

Through this project, the following technical skills are demonstrated:

```text
Python
SQL
Apache Kafka
Apache Spark
Spark Structured Streaming
HDFS
Apache Hive
Docker
Docker Compose
Pandas
NumPy
Scikit-learn
XGBoost
LightGBM
CatBoost
LSTM
Streamlit
Plotly
Folium
Linux
Shell Scripting
Git
GitHub
```

---

# ⚠️ Disclaimer

CrimeScope AI is an **educational and technical demonstration project**.

The predictions and risk scores are intended for demonstrating Big Data, Machine Learning and real-time analytics concepts. They should **not** be interpreted as definitive predictions of criminal behavior or used as a basis for real-world law-enforcement decisions.

---

# 👨‍💻 Author

### Mallesh Sambu

**GitHub:**
https://github.com/Malleshsambu

**Project:**
https://github.com/Malleshsambu/CrimeScope_AI

---

## ⭐ If you find this project interesting

Consider giving the repository a ⭐ on GitHub.

---

### Built with

**Python • Kafka • Spark • HDFS • Hive • Docker • Machine Learning • Streamlit**
