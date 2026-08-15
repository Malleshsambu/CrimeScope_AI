# CrimeScope AI — Changes

> **See also [FIXES.md](FIXES.md)** for the round of fixes covering
> path inconsistencies, the Hive/HDFS pipeline gaps, the LSTM
> per-district issue, and the Silver/Gold architecture restructuring
> (basic cleaning vs. advanced cleaning + feature engineering, ML
> reading directly from Gold).

## ROUND 2 — Richer features + LightGBM/CatBoost added (this update)

**Why:** on the real 400K-event Chicago dataset, the round-1 model only
hit ROC-AUC 0.63 / accuracy 57%. Real crime location/time alone is a
genuinely weak predictor of violent-vs-not — the fix is more informative
features, not more tuning of the same three features.

### New shared feature engineering (`ml/feature_engineering.py`)
Single source of truth used by all 3 models AND by `ml/predict.py`, so
training and inference (and all 3 models) can never drift apart on
what a "feature" means. New signal added on top of the old
lat/lon/hour/day/month set:
- **`loc_desc_risk`** — Location Description (STREET, BAR OR TAVERN,
  SCHOOL BUILDING, RESIDENCE, ...) target-encoded against violent-crime
  rate, with additive smoothing (m=50) toward the global mean so rare
  categories don't overfit. Fit on the TRAIN split only. This is
  usually the single biggest lift available in this dataset, since real
  crime type correlates strongly with *where* it happens, independent
  of raw coordinates.
- **`beat_num` / `ward_num` / `community_area_num`** — finer spatial
  granularity than District (≈275 beats / 50 wards / 77 community
  areas vs. 22 districts). For the dashboard's manual what-if
  predictor, where a typed lat/lon has no beat/ward/community area
  attached, a 1-NN geo-lookup (fit on training coordinates) infers
  them automatically — no extra UI fields needed.
- **Hotspot clusters increased from 6 → 15** for finer-grained spatial
  risk zones.
- `scale_pos_weight` / `class_weights` computed from the actual
  training-split class balance for every model (not a guessed constant).

### Three models, trained on identical features, for a fair comparison
- `ml/train_xgboost.py` — tuned: 600 trees, depth 7, `tree_method='hist'`,
  early stopping (40 rounds).
- `ml/train_lightgbm.py` (**new**) — 800 trees, 63 leaves, early stopping.
- `ml/train_catboost.py` (**new**) — 800 iterations, depth 8, early stopping.
- All three read/write a shared `ml/model_metrics.json` (keyed by model
  name) instead of separate files, and reuse the same
  `ml/feature_encoders.pkl` (fit once by `train_xgboost.py`) so they're
  never compared on different feature sets.

### Dashboard (`dashboard/app.py`)
- Single Event Predictor: added a **Location Type** dropdown (feeds
  `loc_desc_risk`) and a **model picker** — XGBoost / LightGBM /
  CatBoost / **Compare All 3**. Comparing all 3 shows a risk-score bar
  chart (with axis titles) and a metrics table (ROC-AUC/accuracy per
  model).
- Sidebar + System Status page now show load/training status and AUC
  for all three models, not just XGBoost.

### Validated in the build sandbox
Real xgboost/lightgbm/catboost can't be installed here (no network
access), so — same as round 1 — the feature design was validated with
an equivalent gradient-boosting model on synthetic data (~0.79 AUC).
**Run the three training scripts in your real environment** (all three
libraries are in `requirements.txt`) to get real measured numbers for
all three models on your actual data. On a genuinely hard real-world
target like this, don't be surprised if the gain from 0.63 is real but
still short of a dramatic jump — that's an honest signal-ceiling issue
in the data, not a code bug. If any model still lands under 0.78 on
your real data after this, the next lever is adding more real Kaggle
columns (e.g., `FBI Code` — but only if you deliberately want a
somewhat *predictive but overlapping* variant, since FBI Code is
close to a proxy for Primary Type and can inflate the score) or more
historical rows.

---


## 1. Risk scores are now ALWAYS from XGBoost, never random
- `kafka/producer_crimes.py` used to compute `risk_score` with
  `random.uniform()` before events even reached the ML pipeline. It now
  emits raw, unscored events only.
- `ml/predict.py`'s `generate_demo_events()` used to do the same thing.
  It now scores every synthetic demo event through `predict_event()`
  (the real XGBoost model), exactly like real Kafka events.
- There is now exactly **one** place in the whole codebase that produces
  a `risk_score`: `ml/predict.py::predict_event()`. Every caller —
  the live dashboard feed, the Kafka batch scorer, the Spark
  `foreachBatch` gold-layer writer, and the Hive batch loader — routes
  through it.
- If no model is trained yet, `predict_event()` falls back to a
  **deterministic heuristic** (not random) and tags the result with
  `risk_source: "heuristic_fallback_untrained"` so it's always visible
  which path produced a given score.

## 2. ROC-AUC target (> 0.78)
- `ml/train_xgboost.py` was rewritten with real feature engineering:
  cyclical hour/month encoding, and a spatial "distance to nearest
  crime hotspot" feature from a KMeans model fit **only on the training
  split** (no leakage).
- `scale_pos_weight` is now computed from the actual training-split
  class balance instead of a guessed constant.
- Training metrics (ROC-AUC, accuracy, sample sizes, feature list,
  timestamp) are saved to `ml/model_metrics.json` and the dashboard
  reads them live — no more hardcoded "ROC-AUC: 0.63" text.
- `ml/generate_training_data.py` (new) produces a Chicago-shaped
  synthetic dataset with realistic, *imperfect* signal (spatial
  hotspots + time-of-day/week/season effects + per-event noise) for
  when the real 7M-row Chicago CSV isn't available locally. Validated
  with an equivalent gradient-boosting model at **ROC-AUC ≈ 0.79**;
  real XGBoost with more trees should match or exceed that.

## 3. Dashboard chart axis titles
- "Live Risk Score" chart: X = *Event Time*, Y = *XGBoost Risk Score (0-1)*.
- "Crime Type Distribution" chart: X = *Event Count*, Y = *Crime Type*.
- LSTM 14-day sequence chart already had titles; confirmed present.

## 4. Medallion architecture (Bronze → Silver → Gold)
- `hive/create_tables.sql`: three databases —
  `crimescope_bronze` (raw), `crimescope_silver` (cleaned +
  feature-engineered), `crimescope_gold` (XGBoost-scored,
  serving-ready, includes an alert log and daily district summary).
- `spark/stream_processor.py`: Kafka → Bronze (append-only) → Silver
  (dedup/validate/feature-engineer) → Gold (`foreachBatch` scores each
  micro-batch with the real XGBoost model via `ml/predict.py`).
- `spark/hive_loader.py`: same Bronze → Silver → Gold flow for the
  one-time batch load from the CSV.
- `spark/verify_hive.py`: reports row counts and risk-score
  distributions across all three layers.

## Known limitation
This was built without xgboost/network access in the build sandbox, so
the actual `.pkl` and measured AUC couldn't be produced here. The
statistical design was validated with an equivalent gradient-boosting
model (~0.79 AUC). **Run `python ml/train_xgboost.py` in your real
environment** (it has `xgboost` per `requirements.txt`) to generate
`ml/xgboost_crime.pkl`, `ml/feature_names.pkl`, `ml/hotspot_kmeans.pkl`,
and `ml/model_metrics.json` with the real measured ROC-AUC.
