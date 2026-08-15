"""
CRIMESCOPE AI — Kafka Producer: Crime Events
Streams Chicago CSV into Kafka at 1 record/sec
Run: python kafka/producer_crimes.py

NOTE: this producer emits RAW events only (Bronze layer). It does
NOT compute a risk_score -- that used to be done here with
random.uniform(), which is exactly the "randomly calculated risk
score" problem. Risk scoring now happens exactly once, downstream,
in the Gold layer (Spark's foreachBatch in stream_processor.py, or
the dashboard's live feed), always via the trained XGBoost model in
ml/predict.py::predict_event(). Keeping scoring out of the producer
means there's only one place in the whole pipeline that can produce
a risk_score, so it can never drift from what the model says.
"""
from kafka import KafkaProducer
import pandas as pd
import json, time, datetime, sys, os

# FIX (see FIXES.md #1): this used to hardcode
# '~/crimescope/data/Crimes_-_2001_to_Present.csv' while train_xgboost.py
# etc. hardcoded 'data/Crimes_-_2001_to_Present.csv' (relative to cwd) --
# two different locations, so half the scripts broke unless the project
# happened to be unzipped at exactly ~/crimescope. Now every script
# resolves the path the same way via ml/paths.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.paths import resolve_csv_path, data_source_label  # noqa: E402

# ── CONFIG ──────────────────────────────────────────────────────
KAFKA_SERVER = 'localhost:9092'
TOPIC        = 'crime-events'

# prefer_gold=False on purpose: this producer simulates RAW/Bronze
# ingestion (a live feed of un-cleaned events), so it should replay
# the original CSV, not the already advanced-cleaned/feature-engineered
# Gold export -- using Gold here would mean "raw" events had already
# had outliers removed before ever reaching Bronze, which inverts the
# medallion layering.
CSV_PATH     = resolve_csv_path(prefer_gold=False)
SPEED        = 0.5   # seconds between events (use 0.2 for faster demo)

print(f"Data source: {CSV_PATH}  [{data_source_label(CSV_PATH)}]")

VIOLENT = {
    'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
    'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
}

# ── CONNECT TO KAFKA ────────────────────────────────────────────
print("=" * 55)
print("  CRIMESCOPE — Kafka Crime Producer (Bronze / raw events)")
print("=" * 55)

try:
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_SERVER,
        value_serializer=lambda x: json.dumps(x).encode('utf-8'),
        acks='all',
        retries=3
    )
    print(f"✅ Connected to Kafka → {KAFKA_SERVER}")
    print(f"   Topic: {TOPIC}")
except Exception as e:
    print(f"❌ Cannot connect to Kafka: {e}")
    print("   Make sure Docker is running: docker compose up -d")
    sys.exit(1)

# ── LOAD DATA ───────────────────────────────────────────────────
print("\nLoading Chicago crime data (~30 sec)...")
df = pd.read_csv(CSV_PATH, dtype={'District': 'str', 'Beat': 'str'})
df = df.dropna(subset=['Latitude', 'Longitude'])
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date'])
print(f"✅ Loaded {len(df):,} events with valid coordinates")
print(f"\n{'─'*55}")
print(f"  Streaming at {1/SPEED:.0f} events/sec  |  Ctrl+C to stop")
print(f"  Risk scoring happens downstream (Gold layer, XGBoost) —")
print(f"  this producer only emits raw event data.")
print(f"{'─'*55}\n")

# ── STREAM ──────────────────────────────────────────────────────
count = 0
errors = 0

try:
    for _, row in df.iterrows():
        try:
            ctype = str(row.get('Primary Type', 'UNKNOWN')).strip()

            event = {
                # Identifiers
                "event_id":       int(row.get('ID', count)),
                "case_number":    str(row.get('Case Number', '')),
                # Time
                "timestamp":      datetime.datetime.now().isoformat(),
                "original_date":  str(row['Date']),
                "year":           int(row.get('Year', 2024)),
                "hour":           int(row['Date'].hour),
                "day_of_week":    int(row['Date'].dayofweek),
                "month":          int(row['Date'].month),
                "is_weekend":     int(row['Date'].dayofweek >= 5),
                "is_night":       int(row['Date'].hour >= 20 or row['Date'].hour <= 6),
                # Crime info
                "crime_type":     ctype,
                "description":    str(row.get('Description', '')),
                "location_desc":  str(row.get('Location Description', '')),
                "fbi_code":       str(row.get('FBI Code', '')),
                # Location
                "latitude":       float(row['Latitude']),
                "longitude":      float(row['Longitude']),
                "block":          str(row.get('Block', '')),
                "district":       str(row.get('District', '')),
                "beat":           str(row.get('Beat', '')),
                "ward":           str(row.get('Ward', '')),
                "community_area": str(row.get('Community Area', '')),
                # Flags
                "arrest":         bool(row.get('Arrest', False)),
                "domestic":       bool(row.get('Domestic', False)),
                "is_violent":     ctype in VIOLENT,
                # NOTE: no risk_score / risk_level here on purpose --
                # see module docstring. Scoring happens in Gold (XGBoost).
                # Meta
                "city":           "Chicago",
                "source":         "Chicago PD CLEAR System"
            }

            producer.send(TOPIC, value=event)
            count += 1

            emoji = "🔴" if ctype in VIOLENT else "⚪"
            print(
                f"{emoji} [{count:>6}] "
                f"{ctype:<28} | "
                f"({float(row['Latitude']):.4f}, {float(row['Longitude']):.4f}) | "
                f"raw event (unscored)"
            )

            time.sleep(SPEED)

        except Exception as e:
            errors += 1
            if errors <= 10:
                print(f"⚠️  Skip row {count}: {e}")

except KeyboardInterrupt:
    print(f"\n\n⏹  Stopped by user")
    print(f"   Total streamed: {count:,} events")
    print(f"   Errors skipped: {errors}")

finally:
    producer.flush()
    producer.close()
    print("✅ Producer closed cleanly")
