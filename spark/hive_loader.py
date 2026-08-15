"""
CRIMESCOPE AI — Hive Batch Loader (Medallion Architecture)
============================================================
Loads the Chicago CSV from HDFS through four stages using Spark:

  Bronze  raw, as-ingested, no cleaning at all
  Silver  BASIC cleaning: null-drop, dedupe, timestamp parsing,
          coarse lat/lon sanity-range validation
  Gold (feature layer)   ADVANCED cleaning (IQR statistical outlier
          removal on lat/lon) + feature engineering (time features,
          cyclic hour/month encodings) -> crimescope_gold.crime_events_features
          + exported to data/gold_export.csv
  Gold (serving layer)   XGBoost-scored, alert-flagged, dashboard-ready
          -> crimescope_gold.crime_risk_scores, scored directly FROM
          the Gold feature layer above (not from Silver), so the ML
          model reads its input straight from Gold, as intended.

data/gold_export.csv is what ml/train_xgboost.py, train_lightgbm.py,
train_catboost.py and train_lstm.py train on (via
ml/paths.py::resolve_csv_path()) -- see FIXES.md #9.

Gold scoring reuses the exact same trained model as the live dashboard
(ml/xgboost_crime.pkl via ml/predict.py::predict_event) — the batch
and streaming paths never diverge on how risk_score is computed.

Run: spark-submit spark/hive_loader.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import to_timestamp, hour, dayofweek, month, when, col, lit
import pandas as pd

spark = SparkSession.builder \
    .appName("CrimeScope-HiveLoader-Medallion") \
    .config("spark.sql.warehouse.dir",
            "hdfs://namenode:9000/user/hive/warehouse") \
    .config("spark.hadoop.hive.metastore.uris", "thrift://hive:9083") \
    .enableHiveSupport() \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# FIX (see FIXES.md #4): all three writes below use
# .mode("overwrite").partitionBy("ingest_date"). Spark's DEFAULT
# overwrite mode is "static", which means mode("overwrite") deletes
# the ENTIRE target table/path first, not just the partition being
# written -- so running this batch loader AFTER
# spark/stream_processor.py had already appended streaming partitions
# would silently wipe those streaming-written Bronze/Silver/Gold
# partitions out from under it. Setting "dynamic" here scopes
# overwrite to only the partition values actually present in the
# DataFrame being written (i.e. just INGEST_DATE), leaving every
# other partition -- including ones written by the streaming job --
# untouched.
spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

print("✅ Spark + Hive session started (dynamic partition overwrite mode)")

VIOLENT_TYPES = [
    'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
    'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
]
INGEST_DATE = "2024-01-15"

# ════════════════════════════════════════════════════════════════
# BRONZE — load CSV as-is, minimal casting, no cleaning
# ════════════════════════════════════════════════════════════════
print("\nLoading Chicago CSV from HDFS into Bronze...")
raw = spark.read.csv(
    "hdfs://namenode:9000/crimescope/raw/chicago/",
    header=True,
    inferSchema=True
)
print(f"✅ Bronze rows loaded: {raw.count():,}")

bronze = raw \
    .withColumn("event_id", F.monotonically_increasing_id()) \
    .withColumn("raw_timestamp", col("Date")) \
    .withColumn("crime_type", col("Primary Type")) \
    .withColumn("location_desc", col("Location Description").cast("string")) \
    .withColumn("latitude", col("Latitude").cast("double")) \
    .withColumn("longitude", col("Longitude").cast("double")) \
    .withColumn("district", col("District").cast("string")) \
    .withColumn("beat", col("Beat").cast("string")) \
    .withColumn("ward", col("Ward").cast("string")) \
    .withColumn("community_area", col("Community Area").cast("string")) \
    .withColumn("source", lit("batch_csv")) \
    .withColumn("city", lit("Chicago")) \
    .withColumn("ingest_date", lit(INGEST_DATE)) \
    .withColumn("ingest_ts", F.current_timestamp().cast("string"))

spark.sql("CREATE DATABASE IF NOT EXISTS crimescope_bronze")
bronze.write.mode("overwrite") \
    .partitionBy("ingest_date") \
    .format("parquet") \
    .option("path", "hdfs://namenode:9000/crimescope/bronze/crime_events_raw/") \
    .saveAsTable("crimescope_bronze.crime_events_raw")
print("✅ Bronze table written: crimescope_bronze.crime_events_raw")

# ════════════════════════════════════════════════════════════════
# SILVER — BASIC CLEANING ONLY: dedupe + drop-nulls + valid types
# ════════════════════════════════════════════════════════════════
# FIX (see FIXES.md #9): Silver used to ALSO do feature engineering
# (hour/day_of_week/month/cyclic encodings). Per the requested layer
# split, Silver is now strictly "basic cleaning": null-drop, dedupe,
# timestamp parsing, and a coarse sanity-range filter on lat/lon
# (this is a basic validity check, not statistical outlier removal --
# that belongs to Gold, below). No derived/engineered analytical
# columns are added here.
print("\nBuilding Silver (basic cleaning: dedupe + null-drop + validate)...")

# Chicago's rough city bounding box -- rows outside this are not
# "outliers" in a statistical sense, they're just invalid/corrupted
# coordinates (e.g. 0.0, 0.0), so dropping them counts as basic
# cleaning rather than the advanced outlier removal done in Gold.
CHI_LAT_RANGE = (41.60, 42.05)
CHI_LON_RANGE = (-87.95, -87.50)

silver = bronze \
    .dropna(subset=['latitude', 'longitude', 'crime_type']) \
    .dropDuplicates(['event_id']) \
    .withColumn("event_ts", to_timestamp(col("raw_timestamp"), "MM/dd/yyyy hh:mm:ss a")) \
    .withColumn("district_num", col("district").cast("double")) \
    .withColumn("is_violent",  col("crime_type").isin(VIOLENT_TYPES)) \
    .withColumn("processed_ts", F.current_timestamp().cast("string")) \
    .dropna(subset=['event_ts']) \
    .filter(col("latitude").between(*CHI_LAT_RANGE)) \
    .filter(col("longitude").between(*CHI_LON_RANGE))

print(f"✅ Silver rows (basic-cleaned): {silver.count():,}")

spark.sql("CREATE DATABASE IF NOT EXISTS crimescope_silver")
silver.write.mode("overwrite") \
    .partitionBy("ingest_date") \
    .format("parquet") \
    .option("path", "hdfs://namenode:9000/crimescope/silver/crime_events_clean/") \
    .saveAsTable("crimescope_silver.crime_events_clean")
print("✅ Silver table written: crimescope_silver.crime_events_clean")

# ════════════════════════════════════════════════════════════════
# GOLD (feature layer) — ADVANCED CLEANING (outlier removal) +
# FEATURE ENGINEERING. This is now the table ML models read from
# directly (see ml/paths.py::resolve_csv_path(), which prefers
# data/gold_export.csv over the raw CSV).
# ════════════════════════════════════════════════════════════════
print("\nBuilding Gold feature layer (outlier removal + feature engineering)...")

# --- Advanced cleaning: statistical outlier removal via IQR on
# lat/lon, on top of Silver's basic bounding-box filter. This catches
# geographically "valid" but statistically anomalous points (e.g.
# a handful of events far from the city's actual event density).
quantiles = silver.approxQuantile(["latitude", "longitude"],
                                   [0.25, 0.75], 0.01)
lat_q1, lat_q3 = quantiles[0]
lon_q1, lon_q3 = quantiles[1]
lat_iqr, lon_iqr = lat_q3 - lat_q1, lon_q3 - lon_q1
lat_lo, lat_hi = lat_q1 - 3 * lat_iqr, lat_q3 + 3 * lat_iqr
lon_lo, lon_hi = lon_q1 - 3 * lon_iqr, lon_q3 + 3 * lon_iqr
print(f"   IQR outlier bounds: lat[{lat_lo:.4f}, {lat_hi:.4f}]  "
      f"lon[{lon_lo:.4f}, {lon_hi:.4f}]")

cleaned = silver \
    .filter(col("latitude").between(lat_lo, lat_hi)) \
    .filter(col("longitude").between(lon_lo, lon_hi))
n_dropped = silver.count() - cleaned.count()
print(f"   Dropped {n_dropped:,} statistical outlier rows "
      f"(3xIQR beyond lat/lon quartiles)")

# --- Feature engineering: time-derived + cyclic encodings. (Geo
# features like hotspot_dist and the target-encoded loc_desc_risk
# are intentionally NOT computed here -- they are fitted sklearn
# artifacts (ml/feature_encoders.pkl) that ml/predict.py must reload
# at single-event inference time, so they're fit in
# ml/feature_engineering.py against this same Gold export instead of
# being baked into the Parquet/Hive table. See FIXES.md #9 for why.)
PI = 3.14159265358979323846
gold_features = cleaned \
    .withColumn("hour",        hour(col("event_ts"))) \
    .withColumn("day_of_week", dayofweek(col("event_ts")) - lit(1)) \
    .withColumn("month",       month(col("event_ts"))) \
    .withColumn("is_night",    when((col("hour") >= 20) | (col("hour") <= 6), 1).otherwise(0)) \
    .withColumn("is_weekend",  when(col("day_of_week") >= 5, 1).otherwise(0)) \
    .withColumn("hour_sin",  F.sin(2 * PI * col("hour") / 24)) \
    .withColumn("hour_cos",  F.cos(2 * PI * col("hour") / 24)) \
    .withColumn("month_sin", F.sin(2 * PI * col("month") / 12)) \
    .withColumn("month_cos", F.cos(2 * PI * col("month") / 12))

print(f"✅ Gold feature rows: {gold_features.count():,}")

spark.sql("CREATE DATABASE IF NOT EXISTS crimescope_gold")
gold_features.write.mode("overwrite") \
    .partitionBy("ingest_date") \
    .format("parquet") \
    .option("path", "hdfs://namenode:9000/crimescope/gold/crime_events_features/") \
    .saveAsTable("crimescope_gold.crime_events_features")
print("✅ Gold table written: crimescope_gold.crime_events_features "
      "(outlier-removed + feature-engineered -- this is what ML trains on)")

# --- Export Gold features to a local CSV so the pandas/sklearn
# training scripts (ml/train_xgboost.py etc.) can read directly from
# the Gold layer without needing a live Spark session at train time.
# Columns are renamed back to the original Kaggle names and event_ts
# is reformatted to the original date-string format so
# ml/feature_engineering.py works completely unchanged against either
# the raw CSV (dev/offline fallback) or this Gold export (preferred).
export_pdf = gold_features.select(
    col("event_id").alias("ID"),
    col("case_number").alias("Case Number"),
    F.date_format(col("event_ts"), "MM/dd/yyyy hh:mm:ss a").alias("Date"),
    col("crime_type").alias("Primary Type"),
    col("description").alias("Description"),
    col("location_desc").alias("Location Description"),
    col("latitude").alias("Latitude"),
    col("longitude").alias("Longitude"),
    col("district").alias("District"),
    col("beat").alias("Beat"),
    col("ward").alias("Ward"),
    col("community_area").alias("Community Area"),
    col("arrest").alias("Arrest"),
    col("domestic").alias("Domestic"),
).toPandas()

import os as _os
_os.makedirs("/crimescope/data", exist_ok=True)
export_pdf.to_csv("/crimescope/data/gold_export.csv", index=False)
print(f"✅ Exported {len(export_pdf):,} Gold rows -> data/gold_export.csv "
      "(ml/paths.py now prefers this file for ALL training scripts)")

# ════════════════════════════════════════════════════════════════
# GOLD (serving layer) — XGBoost-scored, alert-flagged, dashboard-ready
# Scored FROM the Gold feature table above, not directly from Silver
# -- i.e. "ML takes data directly from the Gold layer".
# ════════════════════════════════════════════════════════════════
from ml.predict import predict_event, DEFAULT_MODEL  # noqa: E402

print(f"\nScoring Gold features → Gold serving with the trained "
      f"{DEFAULT_MODEL} model...")

# Batch-score via Pandas UDF for throughput; falls back to per-partition
# pandas conversion since XGBoost's Booster isn't natively vectorized
# in PySpark without extra plumbing -- this keeps the exact same
# predict_event() code path the live dashboard uses.
silver_pdf_iter = gold_features.select(
    "event_id", "event_ts", "crime_type", "latitude", "longitude",
    "district", "district_num", "beat", "ward", "community_area",
    "location_desc", "is_violent", "hour", "day_of_week",
    "month", "city", "ingest_date"
).toPandas()

print(f"   Scoring {len(silver_pdf_iter):,} events...")


def _score(row):
    result = predict_event(
        lat=row['latitude'], lon=row['longitude'],
        hour=int(row['hour']), day_of_week=int(row['day_of_week']),
        month=int(row['month']), district=float(row['district_num'] or 0),
        location_desc=row.get('location_desc') or 'STREET',
        model_name=DEFAULT_MODEL
    )
    return result['risk_score'], result['risk_level'], result['risk_source']


scored = silver_pdf_iter.apply(_score, axis=1, result_type='expand')
scored.columns = ['risk_score', 'risk_level', 'risk_source']
gold_pdf = pd.concat([silver_pdf_iter, scored], axis=1)

gold_pdf['alert_triggered'] = (gold_pdf['risk_score'] > 0.75) | gold_pdf['is_violent']
gold_pdf['model_version'] = f'{DEFAULT_MODEL}_crime.pkl'

gold = spark.createDataFrame(gold_pdf)

spark.sql("CREATE DATABASE IF NOT EXISTS crimescope_gold")
gold.write.mode("overwrite") \
    .partitionBy("ingest_date") \
    .format("parquet") \
    .option("path", "hdfs://namenode:9000/crimescope/gold/crime_risk_scores/") \
    .saveAsTable("crimescope_gold.crime_risk_scores")
print("✅ Gold table written: crimescope_gold.crime_risk_scores "
      f"({int(gold_pdf['alert_triggered'].sum()):,} alerts flagged)")

# Daily district summary (small aggregate, handy for the dashboard/BI)
summary = gold.groupBy("ingest_date", "district").agg(
    F.count("*").alias("total_events"),
    F.sum(F.col("is_violent").cast("int")).alias("violent_events"),
    F.avg("risk_score").alias("avg_risk_score"),
    F.sum(F.col("alert_triggered").cast("int")).alias("critical_alerts"),
).withColumnRenamed("ingest_date", "summary_date")

summary.write.mode("overwrite") \
    .format("parquet") \
    .option("path", "hdfs://namenode:9000/crimescope/gold/district_daily_summary/") \
    .saveAsTable("crimescope_gold.district_daily_summary")
print("✅ Gold table written: crimescope_gold.district_daily_summary")

# ── VERIFY ───────────────────────────────────────────────────────
print("\n--- VERIFICATION QUERIES ---")
for db, table in [("crimescope_bronze", "crime_events_raw"),
                   ("crimescope_silver", "crime_events_clean"),
                   ("crimescope_gold", "crime_events_features"),
                   ("crimescope_gold", "crime_risk_scores")]:
    spark.sql(f"USE {db}")
    count = spark.sql(f"SELECT COUNT(*) AS total FROM {table}").collect()[0]['total']
    print(f"   {db}.{table}: {count:,} rows")

spark.sql("USE crimescope_gold")
print("\n   Avg risk_score by risk_level (Gold):")
spark.sql("""
    SELECT risk_level, COUNT(*) AS n, ROUND(AVG(risk_score), 3) AS avg_risk
    FROM crime_risk_scores
    GROUP BY risk_level
    ORDER BY avg_risk DESC
""").show()

spark.stop()
print("\n✅ Bronze → Silver → Gold load complete!")
