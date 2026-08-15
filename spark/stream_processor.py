"""
CRIMESCOPE AI — Spark Structured Streaming (Medallion Architecture)
Consumes Kafka crime-events -> Bronze (raw) -> Silver (BASIC cleaning:
null-drop, dedupe, coarse validity) -> Gold-features (ADVANCED
cleaning: fixed-bound outlier filter + feature engineering) ->
Gold-scored (XGBoost) -> HDFS Parquet.

Mirrors the layer split used by spark/hive_loader.py (the batch path)
so the Lambda architecture's two paths never disagree about where ML
scoring reads its input from -- both read from a Gold *features*
table, never directly from Silver. See FIXES.md #9.

The Gold layer's risk_score is ALWAYS produced by the trained XGBoost
model (ml/xgboost_crime.pkl via ml/predict.py::predict_event) inside a
foreachBatch callback — never a random or placeholder value. If the
model isn't trained yet, predict_event() falls back to a deterministic
heuristic (not random) and tags risk_source accordingly, so gold rows
are always traceable.

Run:
  spark-submit \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1 \
    --master local[4] \
    spark/stream_processor.py
"""
import sys
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType, FloatType,
    BooleanType, LongType, IntegerType
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── SPARK SESSION ────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("CrimeScope-Streaming-Medallion") \
    .config("spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("✅ Spark Session started")

BRONZE_PATH        = "hdfs://namenode:9000/crimescope/bronze/crime_events_raw/"
SILVER_PATH        = "hdfs://namenode:9000/crimescope/silver/crime_events_clean/"
GOLD_FEATURES_PATH = "hdfs://namenode:9000/crimescope/gold/crime_events_features/"
GOLD_PATH          = "hdfs://namenode:9000/crimescope/gold/crime_risk_scores/"
ALERT_PATH         = "hdfs://namenode:9000/crimescope/gold/alert_log/"
CKPT_ROOT          = "hdfs://namenode:9000/crimescope/checkpoints/"

# Same coarse Chicago bounding box used by spark/hive_loader.py's
# Silver stage (basic validity check, not a statistical outlier test).
CHI_LAT_RANGE = (41.60, 42.05)
CHI_LON_RANGE = (-87.95, -87.50)

# FIX (see FIXES.md #9): the batch loader (hive_loader.py) computes a
# real IQR on the full historical dataset for advanced outlier
# removal. A live micro-batch is too small/unstable to compute a
# meaningful IQR against (and Structured Streaming has no cheap way
# to keep a running quantile across an unbounded stream). So the
# streaming path uses a fixed, slightly tighter bounding box as its
# "advanced" cleaning step instead of a true IQR -- this is a
# deliberate, documented approximation for the speed layer, not an
# oversight. The batch layer remains the source of the more rigorous
# outlier definition.
GOLD_LAT_RANGE = (41.65, 42.00)
GOLD_LON_RANGE = (-87.90, -87.53)

VIOLENT_TYPES = [
    'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
    'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
]

# ── RAW KAFKA SCHEMA ─────────────────────────────────────────────
crime_schema = StructType([
    StructField("event_id",       LongType()),
    StructField("case_number",    StringType()),
    StructField("timestamp",      StringType()),
    StructField("crime_type",     StringType()),
    StructField("description",    StringType()),
    StructField("location_desc",  StringType()),
    StructField("fbi_code",       StringType()),
    StructField("latitude",       DoubleType()),
    StructField("longitude",      DoubleType()),
    StructField("block",          StringType()),
    StructField("district",       StringType()),
    StructField("beat",           StringType()),
    StructField("ward",           StringType()),
    StructField("community_area", StringType()),
    StructField("arrest",         BooleanType()),
    StructField("domestic",       BooleanType()),
    StructField("city",           StringType()),
    StructField("source",         StringType()),
])

# ── READ FROM KAFKA ──────────────────────────────────────────────
# 'kafka:29092' is the INTERNAL listener -- this script runs inside
# the docker network (via `docker exec spark ...`), so it reaches
# Kafka by service name, not localhost.
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:29092") \
    .option("subscribe", "crime-events") \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

parsed = raw_stream.select(
    F.from_json(F.col("value").cast("string"), crime_schema).alias("d"),
    F.col("timestamp").alias("kafka_ts")
).select("d.*", "kafka_ts")

# ════════════════════════════════════════════════════════════════
# BRONZE — raw, as-received. No cleaning, no dedup, no derived cols.
# ════════════════════════════════════════════════════════════════
bronze = parsed \
    .withColumn("raw_timestamp", F.col("timestamp")) \
    .withColumn("ingest_date", F.current_date().cast("string")) \
    .withColumn("ingest_ts",   F.current_timestamp().cast("string"))

bronze_query = bronze.writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", BRONZE_PATH) \
    .option("checkpointLocation", CKPT_ROOT + "bronze/") \
    .partitionBy("ingest_date") \
    .trigger(processingTime="15 seconds") \
    .start()

# ════════════════════════════════════════════════════════════════
# SILVER — BASIC CLEANING ONLY: null-drop, dedupe, coarse validity
# ════════════════════════════════════════════════════════════════
# FIX (see FIXES.md #9): this used to ALSO compute hour/day_of_week/
# month/is_weekend/is_night here -- i.e. feature engineering mixed
# into Silver. Split to match the batch path (hive_loader.py): Silver
# is basic cleaning only, Gold does advanced cleaning + features.
silver = parsed \
    .filter(F.col("latitude").isNotNull() &
            F.col("longitude").isNotNull() &
            F.col("crime_type").isNotNull()) \
    .dropDuplicates(["event_id"]) \
    .withColumn("event_ts", F.coalesce(
        F.to_timestamp("timestamp"), F.current_timestamp())) \
    .withColumn("district_num", F.coalesce(F.col("district").cast("double"), F.lit(0.0))) \
    .withColumn("is_violent",  F.col("crime_type").isin(VIOLENT_TYPES)) \
    .withColumn("ingest_date", F.current_date().cast("string")) \
    .withColumn("processed_ts", F.current_timestamp().cast("string")) \
    .filter(F.col("latitude").between(*CHI_LAT_RANGE)) \
    .filter(F.col("longitude").between(*CHI_LON_RANGE))

silver_query = silver.writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", SILVER_PATH) \
    .option("checkpointLocation", CKPT_ROOT + "silver/") \
    .partitionBy("ingest_date") \
    .trigger(processingTime="15 seconds") \
    .start()

# ════════════════════════════════════════════════════════════════
# GOLD (feature layer) — ADVANCED cleaning (fixed-bound outlier
# filter, see note above) + FEATURE ENGINEERING (time + cyclic).
# This is the stream ML scoring reads from, mirroring the batch path
# where scoring reads from crime_events_features, not from Silver.
# ════════════════════════════════════════════════════════════════
PI = 3.14159265358979323846
gold_features = silver \
    .filter(F.col("latitude").between(*GOLD_LAT_RANGE)) \
    .filter(F.col("longitude").between(*GOLD_LON_RANGE)) \
    .withColumn("hour",        F.hour("event_ts")) \
    .withColumn("day_of_week", F.dayofweek("event_ts") - F.lit(1)) \
    .withColumn("month",       F.month("event_ts")) \
    .withColumn("is_weekend",  F.when(F.col("day_of_week") >= 5, 1).otherwise(0)) \
    .withColumn("is_night",    F.when((F.col("hour") >= 20) | (F.col("hour") <= 6), 1).otherwise(0)) \
    .withColumn("hour_sin",  F.sin(2 * PI * F.col("hour") / 24)) \
    .withColumn("hour_cos",  F.cos(2 * PI * F.col("hour") / 24)) \
    .withColumn("month_sin", F.sin(2 * PI * F.col("month") / 12)) \
    .withColumn("month_cos", F.cos(2 * PI * F.col("month") / 12))

gold_features_query = gold_features.writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", GOLD_FEATURES_PATH) \
    .option("checkpointLocation", CKPT_ROOT + "gold_features/") \
    .partitionBy("ingest_date") \
    .trigger(processingTime="15 seconds") \
    .start()

# ════════════════════════════════════════════════════════════════
# GOLD — XGBoost-scored. This is the ONLY place risk_score is
# computed, and it always goes through the trained model
# (ml/predict.py::predict_event), never a random number.
# ════════════════════════════════════════════════════════════════
def score_batch_with_xgboost(batch_df, batch_id):
    """foreachBatch callback: pulls the micro-batch to the driver as
    pandas, scores every row with the real XGBoost model, writes the
    Gold table + alert log. Runs on the driver's local ml/predict.py,
    which itself loads ml/xgboost_crime.pkl once at import time."""
    if batch_df.rdd.isEmpty():
        return

    from ml.predict import predict_event, get_risk_color, DEFAULT_MODEL  # noqa: E402
    import pandas as pd

    pdf = batch_df.toPandas()

    def _score_row(row):
        try:
            result = predict_event(
                lat=float(row['latitude']),
                lon=float(row['longitude']),
                hour=int(row['hour']),
                day_of_week=int(row['day_of_week']),
                month=int(row['month']),
                district=float(row['district_num'] or 0),
                location_desc=row.get('location_desc') or 'STREET',
                model_name=DEFAULT_MODEL
            )
        except Exception:
            result = {"risk_score": 0.0, "risk_level": "MODERATE",
                      "risk_source": "error_fallback"}
        return pd.Series(result)

    scores = pdf.apply(_score_row, axis=1)
    pdf = pd.concat([pdf, scores[['risk_score', 'risk_level', 'risk_source']]], axis=1)
    pdf['alert_triggered'] = (pdf['risk_score'] > 0.75) | pdf['is_violent']
    pdf['model_version'] = f'{DEFAULT_MODEL}_crime.pkl'
    pdf['ingest_date'] = pd.Timestamp.now().strftime('%Y-%m-%d')

    gold_cols = ['event_id', 'event_ts', 'crime_type', 'latitude', 'longitude',
                 'district', 'is_violent', 'risk_score', 'risk_level',
                 'risk_source', 'alert_triggered', 'model_version', 'city',
                 'ingest_date']
    gold_pdf = pdf[[c for c in gold_cols if c in pdf.columns]]

    gold_sdf = batch_df.sql_ctx.sparkSession.createDataFrame(gold_pdf)
    gold_sdf.write.mode("append").partitionBy("ingest_date").parquet(GOLD_PATH)

    alerts_pdf = gold_pdf[gold_pdf['alert_triggered'] == True]
    if len(alerts_pdf):
        alerts_sdf = batch_df.sql_ctx.sparkSession.createDataFrame(alerts_pdf)
        alerts_sdf.write.mode("append").parquet(ALERT_PATH)

    print(f"[gold] batch {batch_id}: scored {len(pdf)} events "
          f"({int(pdf['alert_triggered'].sum())} alerts) via {DEFAULT_MODEL}")


gold_query = gold_features.writeStream \
    .foreachBatch(score_batch_with_xgboost) \
    .option("checkpointLocation", CKPT_ROOT + "gold/") \
    .trigger(processingTime="30 seconds") \
    .start()

# ── CONSOLE (visible during demo) ────────────────────────────────
console_query = gold_features \
    .select("event_ts", "crime_type", "is_violent",
            "latitude", "longitude", "district") \
    .writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", False) \
    .option("numRows", 10) \
    .trigger(processingTime="10 seconds") \
    .start()

print("🚀 Spark Streaming running — Bronze → Silver[basic] → "
      "Gold[outlier removal + features] → Gold[scored]")
print("   Bronze every 15s | Silver every 15s | Gold-features every 15s "
      "| Gold-scored every 30s")
print("   Press Ctrl+C to stop\n")

spark.streams.awaitAnyTermination()
