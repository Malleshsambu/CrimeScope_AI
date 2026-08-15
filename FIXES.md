# CrimeScope AI — Fixes Applied

This document lists every issue identified in review and exactly what
was changed to address it. Numbers match the `# FIX (see FIXES.md #N)`
comments left in the code, so you can trace any change back to its
source and vice versa — useful if you get asked about any of this
in a viva.

---

## #1 — Inconsistent CSV paths across the project

**Problem:** `train_xgboost.py`, `train_lightgbm.py`, `train_catboost.py`,
and `generate_maps.py` hardcoded `data/Crimes_-_2001_to_Present.csv`
(relative to the caller's working directory), while `producer_crimes.py`,
`train_lstm.py`, and `explore.py` hardcoded
`~/crimescope/data/Crimes_-_2001_to_Present.csv` (a fixed home-directory
path). Unless the project was unzipped at exactly `~/crimescope`, half
the scripts failed with `FileNotFoundError`.

**Fix:** Added `ml/paths.py`, a single shared module with
`resolve_csv_path()`. Every script that needs the dataset now imports
this instead of hardcoding a path. Resolution is relative to the
project root (not the caller's cwd), with a documented fallback order.

**Files changed:** `ml/paths.py` (new), `kafka/producer_crimes.py`,
`explore.py`, `ml/train_xgboost.py`, `ml/train_lightgbm.py`,
`ml/train_catboost.py`, `ml/train_lstm.py`, `ml/generate_maps.py`.

---

## #2 — `hive_loader.py` read from an HDFS path nothing ever populated

**Problem:** `spark/hive_loader.py` reads from
`hdfs://namenode:9000/crimescope/raw/chicago/`, but no script anywhere
in the project ever ran `hdfs dfs -put` to get the CSV there. Running
the batch loader on a fresh checkout failed immediately with
"Path does not exist."

**Fix:** Added `hive/upload_to_hdfs.sh`, the missing upload step.
Wired it into `start_demo.sh` under the new `--with-hive` flag so it
runs automatically as part of the demo instead of being an
undocumented manual step.

**Files changed:** `hive/upload_to_hdfs.sh` (new), `start_demo.sh`.

---

## #3 — The Hive/medallion pipeline was never wired into the demo

**Problem:** `start_demo.sh` ran Kafka + Spark Streaming + the
dashboard, but never created the Hive databases or ran the batch
loader — the entire Bronze/Silver/Gold pipeline had to be triggered by
hand, with no documentation telling you to do so.

**Fix:** Added a `--with-hive` flag to `start_demo.sh`. When passed, it
creates the Hive tables, uploads the CSV to HDFS (#2), runs the batch
loader, verifies the tables, and pulls the Gold export out of the
Spark container to the host.

**Files changed:** `start_demo.sh`.

---

## #4 — `hive_loader.py`'s overwrite mode could wipe streaming data

**Problem:** All three writes in `hive_loader.py` used
`mode("overwrite")`. Spark's default overwrite mode is **static**,
meaning it deletes the *entire* target table/path before writing —
not just the partition being written. Running the batch loader after
`stream_processor.py` had already appended streaming-written
Bronze/Silver/Gold partitions would silently delete those partitions.
This was the likely explanation for the "did the Hive loader overwrite
affect streaming partitions" question raised during the original
build.

**Fix:** `spark.conf.set("spark.sql.sources.partitionOverwriteMode",
"dynamic")`, which scopes `mode("overwrite")` to only the partition
values actually present in the DataFrame being written (i.e. just
`INGEST_DATE`), leaving every other partition — including
streaming-written ones — untouched.

**Files changed:** `spark/hive_loader.py`.

---

## #5 — LSTM was trained on one district but the dashboard implied per-district forecasts

**Problem:** `train_lstm.py` fit a single `MinMaxScaler` and LSTM on
**District 8's** daily counts only. The dashboard's LSTM tab had a
district picker (1, 2, 3, 5, 7, 8, 11, 14, 25) that looked like it
changed the forecast, but `predict_next_day()` never received the
selected district — every district silently got District 8's model and
scale applied to it, which is not a valid forecast for districts with
very different crime-count magnitudes.

**Fix:** `train_lstm.py` now trains on every district the dashboard
exposes, fitting a separate `MinMaxScaler` per district (so each
district's sequence is normalized to its own range) before pooling all
normalized sequences into one shared LSTM. Saves
`ml/lstm_scalers.pkl`, keyed by district, plus a global fallback
scaler. `ml/predict.py::predict_next_day()` now accepts a `district`
argument and picks the matching scaler; the dashboard passes
`selected_district` through instead of discarding it.

**Files changed:** `ml/train_lstm.py`, `ml/predict.py`, `dashboard/app.py`.

---

## #6 — LSTM tab's default "historical data" was random on every rerun

**Problem:** The 14-day input fields defaulted to
`random.randint(20, 80)`, regenerated on **every** Streamlit rerun
(which happens on any UI interaction). Unless a user manually retyped
all 14 values, the forecast ran on fabricated numbers that also jumped
around between reruns — the same "random data standing in for a real
value" problem previously fixed for `risk_score`, resurfacing in the
forecast input.

**Fix:** Seed values are now generated once per district
(deterministically, via `np.random.default_rng(int(district))`) and
cached in `st.session_state` under a per-district key, so they're
stable across reruns and at least plausibly scaled per district
instead of uniformly random 20–80 regardless of district size.

**Files changed:** `dashboard/app.py`.

---

## #7 — Silent divergence risk between the 3 models' encoders

**Problem:** `train_lightgbm.py`/`train_catboost.py` are supposed to
reuse `train_xgboost.py`'s saved `feature_encoders.pkl` for an
apples-to-apples 3-way comparison. If run before `train_xgboost.py`
ever ran, they silently fit their own encoders instead, with only a
printed warning — easy to miss, and the "fair comparison" claim in the
original `CHANGES.md` would quietly become false with no hard error.

**Fix:** Added a `shared_encoders_used` boolean, now recorded directly
in `model_metrics.json` for both models (not just printed), so it's
auditable after the fact rather than relying on someone having watched
the console output during training.

**Files changed:** `ml/train_lightgbm.py`, `ml/train_catboost.py`.

---

## #8 — `kafka-python` is an unmaintained dependency

**Problem:** `kafka-python==2.0.2` has no official release compatible
with Python 3.12+. Rebuilding the environment on a newer machine could
break the Kafka producer/consumer with no obvious cause.

**Fix:** Documented in `requirements.txt` with the recommended
drop-in replacement (`kafka-python-ng`, same `import kafka`) and the
Python-version workaround.

**Files changed:** `requirements.txt`.

---

## #9 — Training bypassed the medallion pipeline; Silver/Gold didn't match the requested layer split

This was the largest change, requested explicitly: **Silver = basic
cleaning + dedup**, **Gold = advanced cleaning (outlier removal) +
feature engineering**, and **ML models read directly from Gold**.

**Problem (original):** `train_xgboost.py`, `train_lightgbm.py`,
`train_catboost.py`, and `train_lstm.py` all read the **raw Kaggle
CSV** directly and re-cleaned it themselves in pandas — completely
bypassing Bronze/Silver/Gold. Separately, the dashboard's EDA/stats
pages also read the raw CSV directly, never querying Hive/Gold at all.
The elaborate medallion pipeline that `hive_loader.py` built was
effectively write-only: nothing downstream ever read from it.

**Problem (layer boundaries):** Even where cleaning existed, Silver
was doing more than "basic" cleaning — it also computed engineered
time features (hour, day_of_week, month, cyclic encodings), which
blurred the Silver/Gold distinction requested.

**Fix — re-architected the layers:**

- **Silver** (`spark/hive_loader.py`, `spark/stream_processor.py`) is
  now strictly *basic* cleaning: null-drop, dedupe on `event_id`,
  timestamp parsing, and a coarse Chicago bounding-box validity check.
  No derived/engineered analytical columns.
- **Gold (feature layer)** — new table `crimescope_gold.crime_events_features`
  — does *advanced* cleaning (IQR-based statistical outlier removal on
  lat/lon, 3×IQR beyond the quartiles, on top of Silver's basic
  bounding-box check) and *feature engineering* (hour, day_of_week,
  month, is_weekend, is_night, and cyclic hour/month sin-cos
  encodings). This table is exported to `data/gold_export.csv`.
- **Gold (serving layer)** — the existing `crime_risk_scores`,
  `hotspot_predictions`, `alert_log`, `district_daily_summary` tables
  — is now scored **from the Gold feature layer**, not from Silver
  directly, so ML output is traceably downstream of ML input.
- **`ml/paths.py`** now prefers `data/gold_export.csv` over the raw
  CSV (see #1), so **every training script and the dashboard now read
  from the Gold layer automatically**, with the raw CSV only used as
  an offline/dev fallback when the Spark/Hive cluster hasn't been run.
  The dashboard sidebar now shows a live badge (🟢/🟡) indicating which
  data source is actually active.
- Fixed a bug this surfaced: `model_metrics.json`'s `data_source`
  field was **hardcoded** to `"real_chicago_csv"` in all three
  trainers, so it would have silently misreported the source even
  after this fix — now correctly derived via
  `data_source_label(CSV_PATH)`.
- The streaming path (`stream_processor.py`) got the same Silver/Gold
  split. Note one deliberate approximation: the batch loader computes
  a true IQR over the full historical dataset for outlier removal;
  a live micro-batch is too small to compute a meaningful IQR against,
  and Structured Streaming has no cheap running-quantile primitive, so
  the streaming path uses a fixed, slightly tighter bounding box as
  its "advanced cleaning" step instead. This is documented in the code
  as an intentional streaming-specific approximation, not an
  oversight — the batch layer remains the more statistically rigorous
  source.
- **What's intentionally *not* moved into Spark:** `hotspot_dist`
  (KMeans distance-to-cluster-centroid) and `loc_desc_risk`
  (target-encoded location-type risk) are still fitted in
  `ml/feature_engineering.py` using scikit-learn, against the Gold
  export, rather than computed inside the Spark job. These are
  **fitted model artifacts** (saved as `ml/feature_encoders.pkl`) that
  `ml/predict.py` must reload identically at single-event inference
  time for the dashboard's live "what-if" predictor. Re-implementing
  KMeans-distance and target-encoding lookups a second time inside the
  Spark job would create exactly the kind of two-independent-copies
  drift risk this fix is meant to eliminate, so they're fit once, in
  one place, against Gold's already advanced-cleaned data.
- Removed the standalone `spark/export_silver_to_csv.py` (an earlier,
  now-superseded version of this fix) since its job is now handled
  inline by `hive_loader.py`'s Gold-feature stage in one consistent
  pipeline run.

**Files changed:** `spark/hive_loader.py`, `spark/stream_processor.py`,
`spark/verify_hive.py`, `hive/create_tables.sql`, `ml/paths.py`,
`ml/train_xgboost.py`, `ml/train_lightgbm.py`, `ml/train_catboost.py`,
`dashboard/app.py`, `start_demo.sh`. Removed:
`spark/export_silver_to_csv.py`.

---

## Net result — data flow, before vs. after

**Before:**
```
Kaggle CSV → pandas (re-cleaned independently) → ml/train_*.py → models
Kaggle CSV → pandas → dashboard EDA charts
Bronze → Silver → Gold (Hive)   [built, verified, never read by anything]
```

**After:**
```
Kaggle CSV → HDFS → Spark:
  Bronze (raw)
    → Silver (basic clean: dedup + null-drop + validity)
      → Gold-features (advanced clean: IQR outlier removal + feature engineering)
        → exported to data/gold_export.csv
        → Gold-scored (ML output, via ml/predict.py)

ml/train_xgboost.py, train_lightgbm.py, train_catboost.py, train_lstm.py
  → read data/gold_export.csv (ml/paths.py::resolve_csv_path())

dashboard/app.py
  → EDA/stats charts read data/gold_export.csv too
  → live feed still reads Kafka directly (by design — it's simulating
    a real-time raw event stream, not querying a batch table)
  → sidebar badge shows which data source is active
```

## Known remaining limitation (documented, not hidden)

The dashboard's live feed and EDA charts read `data/gold_export.csv`
(a file on disk) rather than querying `crimescope_gold.crime_events_features`
directly over a live Spark/Hive/JDBC connection. A true live connection
would need an actually-running cluster to build and validate against,
which wasn't available to verify in this environment. The file-based
export is a legitimate and common lightweight pattern (it's exactly
what a BI tool's "extract" mode does), and it keeps training and the
dashboard reading identical data — but if you want a fully live
Streamlit → Hive connection, that's the next integration step, and
it's worth flagging as a known scope boundary rather than claiming
it's done.
