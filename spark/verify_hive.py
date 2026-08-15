"""
CRIMESCOPE AI — Hive Verification (Medallion Architecture, via Spark)
Hive's bundled local-MapReduce execution engine is deprecated/flaky
in this image -- Spark talks to the same metastore and already
proved reliable for both the write and the COUNT(*) check.
Run: docker exec spark spark-submit /crimescope/spark/verify_hive.py
"""
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("CrimeScope-HiveVerify-Medallion") \
    .config("spark.sql.warehouse.dir", "hdfs://namenode:9000/user/hive/warehouse") \
    .config("spark.hadoop.hive.metastore.uris", "thrift://hive:9083") \
    .enableHiveSupport() \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

LAYERS = [
    ("crimescope_bronze", "crime_events_raw"),
    ("crimescope_silver", "crime_events_clean"),
    ("crimescope_gold",   "crime_events_features"),  # advanced-cleaned + engineered, ML's input
    ("crimescope_gold",   "crime_risk_scores"),        # ML output, scored from crime_events_features
]

print("\n" + "=" * 55)
print("  MEDALLION LAYER ROW COUNTS")
print("=" * 55)
counts = {}
for db, table in LAYERS:
    spark.sql(f"USE {db}")
    try:
        count = spark.sql(f"SELECT COUNT(*) AS total FROM {table}").collect()[0]['total']
    except Exception as e:
        count = None
        print(f"   ⚠️  {db}.{table} not found yet ({e})")
    counts[table] = count
    if count is not None:
        print(f"   {db}.{table:<24} {count:>12,} rows")

# Sanity check: silver should be <= bronze (basic cleaning drops bad
# rows), gold_features should be <= silver (advanced/statistical
# outlier removal drops a few more), gold_scores should equal
# gold_features (every Gold-feature event gets scored -- ML reads
# straight from crime_events_features, not from Silver).
b = counts.get("crime_events_raw")
s = counts.get("crime_events_clean")
gf = counts.get("crime_events_features")
gs = counts.get("crime_risk_scores")
if b is not None and s is not None:
    print(f"\n   Silver retained {s / b * 100:.1f}% of Bronze rows "
          f"after basic cleaning")
if s is not None and gf is not None:
    print(f"   Gold(features) retained {gf / s * 100:.1f}% of Silver rows "
          f"after advanced/statistical outlier removal")
if gf is not None and gs is not None:
    status = "✅ matches" if gf == gs else "⚠️  MISMATCH — some Gold-feature rows weren't scored"
    print(f"   Gold(scored) row count vs Gold(features): {status} ({gs:,} vs {gf:,})")

print("\n" + "=" * 55)
print("  TOP 5 CRIME TYPES (Silver)")
print("=" * 55)
spark.sql("USE crimescope_silver")
spark.sql("""
    SELECT crime_type, COUNT(*) AS cnt
    FROM crime_events_clean
    GROUP BY crime_type
    ORDER BY cnt DESC
    LIMIT 5
""").show(truncate=False)

print("=" * 55)
print("  RISK SCORE DISTRIBUTION (Gold — XGBoost-scored)")
print("=" * 55)
spark.sql("USE crimescope_gold")
spark.sql("""
    SELECT risk_level, risk_source, COUNT(*) AS n,
           ROUND(AVG(risk_score), 3) AS avg_risk_score
    FROM crime_risk_scores
    GROUP BY risk_level, risk_source
    ORDER BY avg_risk_score DESC
""").show(truncate=False)

spark.stop()
print("✅ Verification complete!")
