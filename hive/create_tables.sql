-- CRIMESCOPE AI — Hive Table Definitions (Medallion Architecture)
-- Bronze  = raw, as-ingested events (append-only, minimal transformation)
-- Silver  = BASIC cleaning only: deduplicated, nulls dropped, coarse
--           lat/lon sanity-range validated. No engineered/derived
--           analytical columns.
-- Gold    = two tables with two different jobs:
--             1. crime_events_features  = ADVANCED cleaning (IQR
--                statistical outlier removal) + feature engineering
--                (time features, cyclic encodings). ML MODELS READ
--                DIRECTLY FROM THIS TABLE (exported to
--                data/gold_export.csv -- see ml/paths.py).
--             2. crime_risk_scores / hotspot_predictions / alert_log /
--                district_daily_summary = ML OUTPUT, scored from
--                table 1, serving-ready for the dashboard/BI layer.
--
-- Run inside Hive shell: hive -f hive/create_tables.sql

-- ════════════════════════════════════════════════════════════════
-- BRONZE LAYER — raw ingestion, source of truth, never overwritten
-- ════════════════════════════════════════════════════════════════
CREATE DATABASE IF NOT EXISTS crimescope_bronze
COMMENT 'CrimeScope AI — Bronze layer: raw Kafka/CSV ingestion';

USE crimescope_bronze;

CREATE EXTERNAL TABLE IF NOT EXISTS crime_events_raw (
    event_id      BIGINT,
    case_number   STRING,
    raw_timestamp STRING,
    crime_type    STRING,
    description   STRING,
    location_desc STRING,
    fbi_code      STRING,
    latitude      DOUBLE,
    longitude     DOUBLE,
    block         STRING,
    district      STRING,
    beat          STRING,
    ward          STRING,
    community_area STRING,
    arrest        BOOLEAN,
    domestic      BOOLEAN,
    city          STRING,
    source        STRING,          -- 'kafka' | 'batch_csv'
    ingest_ts     STRING
)
COMMENT 'Raw, unvalidated events exactly as received. No cleaning, no dedup, no derived columns.'
PARTITIONED BY (ingest_date STRING)
STORED AS PARQUET
LOCATION '/crimescope/bronze/crime_events_raw/';

-- ════════════════════════════════════════════════════════════════
-- SILVER LAYER — BASIC CLEANING ONLY (dedupe, null-drop, validate)
-- ════════════════════════════════════════════════════════════════
CREATE DATABASE IF NOT EXISTS crimescope_silver
COMMENT 'CrimeScope AI — Silver layer: basic cleaning (dedup + null-drop + validated), NO feature engineering';

USE crimescope_silver;

CREATE EXTERNAL TABLE IF NOT EXISTS crime_events_clean (
    event_id       BIGINT,
    case_number    STRING,
    event_ts       STRING,         -- parsed, valid timestamp
    crime_type     STRING,
    description    STRING,
    location_desc  STRING,
    latitude       DOUBLE,         -- coarse Chicago bounding-box validated
    longitude      DOUBLE,         -- coarse Chicago bounding-box validated
    district       STRING,
    district_num   DOUBLE,
    beat           STRING,
    ward           STRING,
    community_area STRING,
    arrest         BOOLEAN,
    domestic       BOOLEAN,
    is_violent     BOOLEAN,        -- label lookup, not an engineered feature
    city           STRING,
    source         STRING,
    processed_ts   STRING
)
COMMENT 'Deduplicated on event_id, nulls in lat/lon/crime_type dropped, coarse lat/lon range validated. Basic cleaning only -- no engineered/derived analytical columns (see Gold for those).'
PARTITIONED BY (ingest_date STRING)
STORED AS PARQUET
LOCATION '/crimescope/silver/crime_events_clean/';

-- ════════════════════════════════════════════════════════════════
-- GOLD LAYER — (1) advanced-cleaned + feature-engineered ML input,
--              (2) ML-scored, alert-flagged, serving-ready output
-- ════════════════════════════════════════════════════════════════
CREATE DATABASE IF NOT EXISTS crimescope_gold
COMMENT 'CrimeScope AI — Gold layer: advanced-cleaned/feature-engineered ML input + ML-scored serving-ready output';

USE crimescope_gold;

-- Table 0: ADVANCED CLEANING (IQR outlier removal on lat/lon, on top
-- of Silver's basic bounding-box filter) + FEATURE ENGINEERING (time
-- features, cyclic encodings). This is what ML models read directly
-- from -- also exported to data/gold_export.csv for the pandas/sklearn
-- training scripts (see spark/hive_loader.py and ml/paths.py).
CREATE EXTERNAL TABLE IF NOT EXISTS crime_events_features (
    event_id       BIGINT,
    case_number    STRING,
    event_ts       STRING,
    crime_type     STRING,
    description    STRING,
    location_desc  STRING,
    latitude       DOUBLE,         -- statistical (3xIQR) outliers removed
    longitude      DOUBLE,         -- statistical (3xIQR) outliers removed
    district       STRING,
    district_num   DOUBLE,
    beat           STRING,
    ward           STRING,
    community_area STRING,
    is_violent     BOOLEAN,        -- training label
    hour           INT,            -- engineered
    day_of_week    INT,            -- engineered
    month          INT,            -- engineered
    is_weekend     INT,            -- engineered
    is_night       INT,            -- engineered
    hour_sin       DOUBLE,         -- engineered (cyclic)
    hour_cos       DOUBLE,         -- engineered (cyclic)
    month_sin      DOUBLE,         -- engineered (cyclic)
    month_cos      DOUBLE,         -- engineered (cyclic)
    city           STRING
)
COMMENT 'Advanced-cleaned (IQR outlier removal) + feature-engineered (time/cyclic features). ML models train and predict directly from this table / its CSV export. hotspot_dist and loc_desc_risk are NOT here -- they are fitted sklearn artifacts computed in ml/feature_engineering.py against this table''s export, since predict.py must reload the same fitted encoder at single-event inference time.'
PARTITIONED BY (ingest_date STRING)
STORED AS PARQUET
LOCATION '/crimescope/gold/crime_events_features/';

-- Table 1: every Gold-feature event, scored by the trained XGBoost model
CREATE EXTERNAL TABLE IF NOT EXISTS crime_risk_scores (
    event_id         BIGINT,
    event_ts         STRING,
    crime_type       STRING,
    latitude         DOUBLE,
    longitude        DOUBLE,
    district         STRING,
    is_violent       BOOLEAN,
    risk_score       FLOAT,        -- predict_proba()[:, 1] from the production model
    risk_level       STRING,       -- CRITICAL | HIGH | MODERATE
    risk_source      STRING,       -- 'xgboost' | 'lightgbm' | 'catboost' (never 'random')
    alert_triggered  BOOLEAN,      -- risk_score > 0.75 OR is_violent
    model_version    STRING,       -- e.g. 'xgboost_crime.pkl', tied to model_metrics.json
    city             STRING
)
COMMENT 'Risk score for every Gold-feature event (scored from crime_events_features, not from Silver directly), always produced by ml/predict.py::predict_event() using one of the three trained gradient-boosting models (XGBoost/LightGBM/CatBoost). Never a random placeholder.'
PARTITIONED BY (ingest_date STRING)
STORED AS PARQUET
LOCATION '/crimescope/gold/crime_risk_scores/';

-- Table 2: LSTM 14-day hotspot forecasts
CREATE TABLE IF NOT EXISTS hotspot_predictions (
    pred_id         STRING,
    created_at      STRING,
    district        STRING,
    predicted_count INT,
    trend           STRING,        -- rising | falling | stable
    confidence      STRING,
    horizon_days    INT,
    city             STRING
)
STORED AS PARQUET
LOCATION '/crimescope/gold/hotspot_predictions/';

-- Table 3: alert log (subset of crime_risk_scores where alert_triggered = true)
CREATE TABLE IF NOT EXISTS alert_log (
    alert_id    STRING,
    alert_time  STRING,
    crime_type  STRING,
    latitude    DOUBLE,
    longitude   DOUBLE,
    risk_score  FLOAT,
    risk_level  STRING,
    district    STRING,
    city        STRING
)
STORED AS PARQUET
LOCATION '/crimescope/gold/alert_log/';

-- Table 4: daily district-level aggregates for dashboard/BI consumption
CREATE TABLE IF NOT EXISTS district_daily_summary (
    summary_date       STRING,
    district           STRING,
    total_events       BIGINT,
    violent_events     BIGINT,
    avg_risk_score     FLOAT,
    critical_alerts    BIGINT,
    city               STRING
)
STORED AS PARQUET
LOCATION '/crimescope/gold/district_daily_summary/';

-- Verify all three layers
SELECT 'bronze'          AS layer, COUNT(*) AS row_count FROM crimescope_bronze.crime_events_raw
UNION ALL
SELECT 'silver'          AS layer, COUNT(*) AS row_count FROM crimescope_silver.crime_events_clean
UNION ALL
SELECT 'gold_features'   AS layer, COUNT(*) AS row_count FROM crimescope_gold.crime_events_features
UNION ALL
SELECT 'gold_scores'     AS layer, COUNT(*) AS row_count FROM crimescope_gold.crime_risk_scores;
