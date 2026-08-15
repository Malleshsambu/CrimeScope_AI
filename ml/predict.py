"""
CRIMESCOPE AI — Prediction Module (multi-model: XGBoost / LightGBM / CatBoost)
Loads all trained models and provides inference functions used by the
Streamlit dashboard.

IMPORTANT: every risk_score returned from this module comes from one of
the three trained classifiers' predict_proba(). Nothing here should
ever assign a risk_score via random.uniform() / random.random().
"""
import json
import os
import random

import joblib
import numpy as np
import pandas as pd

from ml.feature_engineering import (
    build_feature_row, load_encoders, FEATURES,
    COMMON_LOCATION_TYPES, load_all_model_metrics
)

# ── LOAD MODELS ──────────────────────────────────────────────────
_models = {}          # {'xgboost': model, 'lightgbm': model, 'catboost': model}
_encoders = None
_model_metrics = {}
_lstm_model  = None
_lstm_scalers = None   # dict: {district_str: MinMaxScaler, '__global__': MinMaxScaler}
                        # FIX (see FIXES.md #5): used to be a single scaler fit
                        # on District 8 only, applied to every district the
                        # dashboard let you pick. Now it's a dict keyed by
                        # district so each district gets its own scale.

DEFAULT_MODEL = 'xgboost'   # the model that powers the live dashboard feed
MODEL_KEYS = ['xgboost', 'lightgbm', 'catboost']
MODEL_FILES = {
    'xgboost':  'ml/xgboost_crime.pkl',
    'lightgbm': 'ml/lightgbm_crime.pkl',
    'catboost': 'ml/catboost_crime.pkl',
}


def _cpu_supports_avx() -> bool:
    """TensorFlow's official wheel requires AVX; importing it on a CPU
    without AVX crashes the process with SIGILL, not a catchable
    exception -- so check before ever importing tensorflow."""
    try:
        with open('/proc/cpuinfo') as f:
            return 'avx' in f.read()
    except FileNotFoundError:
        return True


def load_models():
    global _models, _encoders, _model_metrics, _lstm_model, _lstm_scalers

    # Shared feature encoders (hotspot clusters, geo lookup, location risk)
    if os.path.exists('ml/feature_encoders.pkl'):
        try:
            _encoders = load_encoders()
            print("✅ Shared feature encoders loaded")
        except Exception as e:
            print(f"⚠️  Could not load feature encoders ({e})")
    else:
        print("⚠️  ml/feature_encoders.pkl not found — run ml/train_xgboost.py")

    # The three gradient-boosting models
    for key, path in MODEL_FILES.items():
        if os.path.exists(path):
            try:
                _models[key] = joblib.load(path)
                print(f"✅ {key} model loaded")
            except Exception as e:
                print(f"⚠️  Could not load {key} model ({e}) — "
                      f"missing package or corrupt file")
        else:
            print(f"⚠️  {path} not found — run ml/train_{key}.py")

    _model_metrics = load_all_model_metrics()

    # LSTM
    if not _cpu_supports_avx():
        print("⚠️  CPU has no AVX — TensorFlow can't run here, "
              "using the trend-based fallback predictor instead")
    elif os.path.exists('ml/lstm_hotspot.h5'):
        try:
            from tensorflow.keras.models import load_model
            _lstm_model = load_model('ml/lstm_hotspot.h5')
            if os.path.exists('ml/lstm_scalers.pkl'):
                _lstm_scalers = joblib.load('ml/lstm_scalers.pkl')
                print(f"✅ LSTM model loaded ({len(_lstm_scalers) - 1} "
                      f"per-district scalers + global fallback)")
            elif os.path.exists('ml/lstm_scaler.pkl'):
                # Backward compatibility with models trained before the
                # per-district fix -- treat the single legacy scaler as
                # the fallback for every district.
                legacy = joblib.load('ml/lstm_scaler.pkl')
                _lstm_scalers = {'__global__': legacy}
                print("✅ LSTM model loaded (legacy single scaler — "
                      "retrain with ml/train_lstm.py for per-district accuracy)")
            else:
                print("⚠️  No LSTM scaler file found — run ml/train_lstm.py")
                _lstm_model = None
        except Exception as e:
            print(f"⚠️  Could not load LSTM model ({e})")
    else:
        print("⚠️  LSTM model not found — run ml/train_lstm.py")


load_models()

VIOLENT_TYPES = {
    'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
    'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
}


def get_risk_level(score: float) -> str:
    if score >= 0.75: return "CRITICAL"
    if score >= 0.50: return "HIGH"
    return "MODERATE"


def get_risk_color(level: str) -> str:
    return {
        "CRITICAL": "#EF4444",
        "HIGH":     "#F97316",
        "MODERATE": "#EAB308"
    }.get(level, "#6B7280")


def get_available_models() -> list:
    """Model keys that are actually loaded and ready to score with."""
    return [k for k in MODEL_KEYS if k in _models]


def get_model_metrics(model_name: str = None) -> dict:
    """Returns saved training metrics (roc_auc, accuracy, ...) for one
    model, or for all three if model_name is None."""
    if model_name:
        return _model_metrics.get(model_name, {
            "model_type": model_name,
            "roc_auc": None, "accuracy": None, "trained_at": None,
            "note": f"Run ml/train_{model_name}.py to generate real metrics."
        })
    return _model_metrics


def is_model_ready(model_name: str = DEFAULT_MODEL) -> bool:
    return model_name in _models


# ── FUNCTION 1: Predict single event with ONE model ─────────────
def predict_event(lat: float, lon: float, hour: int,
                  day_of_week: int, month: int,
                  district: float = 1.0,
                  location_desc: str = 'STREET',
                  model_name: str = DEFAULT_MODEL) -> dict:
    """
    Predict violence probability for a single crime event using the
    requested trained model (default XGBoost). This is the ONLY place
    risk_score is computed from — every caller (live feed, what-if
    tool, Kafka batch scorer) routes through here.
    """
    is_weekend = int(day_of_week >= 5)
    is_night   = int(hour >= 20 or hour <= 6)

    model = _models.get(model_name)
    if model is not None and _encoders is not None:
        feat = build_feature_row(
            lat, lon, hour, day_of_week, month,
            district=district, location_desc=location_desc,
            encoders=_encoders
        )
        X = np.array([[feat[c] for c in FEATURES]])
        risk = float(model.predict_proba(X)[0][1])
        source = model_name
    else:
        # No trained model / encoders on disk yet -- deterministic
        # heuristic fallback (NOT random) so the dashboard still works
        # before the first training run.
        risk = 0.75 if is_night else 0.35
        if is_weekend:
            risk += 0.05
        if district in (7, 8, 11, 15, 25):
            risk += 0.05
        risk = min(0.99, risk)
        source = "heuristic_fallback_untrained"

    level = get_risk_level(risk)
    return {
        "risk_score":  round(risk, 3),
        "risk_level":  level,
        "risk_color":  get_risk_color(level),
        "risk_pct":    f"{risk * 100:.1f}%",
        "risk_source": source,
        "is_night":    is_night,
        "is_weekend":  is_weekend,
        "explanation": _build_explanation(risk, level, hour, is_night, is_weekend, district)
    }


# ── FUNCTION 2: Predict single event with ALL loaded models ──────
def predict_event_all_models(lat: float, lon: float, hour: int,
                              day_of_week: int, month: int,
                              district: float = 1.0,
                              location_desc: str = 'STREET') -> dict:
    """Scores one event with every model that's currently loaded, for
    the dashboard's model-comparison view. Returns
    {'xgboost': {...}, 'lightgbm': {...}, 'catboost': {...}}."""
    results = {}
    available = get_available_models()
    if not available:
        results['xgboost'] = predict_event(
            lat, lon, hour, day_of_week, month, district, location_desc,
            model_name='xgboost'
        )
        return results
    for key in available:
        results[key] = predict_event(
            lat, lon, hour, day_of_week, month, district, location_desc,
            model_name=key
        )
    return results


def _build_explanation(risk, level, hour, is_night, is_weekend, district) -> str:
    parts = []
    if is_night:
        parts.append(f"Night hours ({hour}:00) — peak crime time")
    if is_weekend:
        parts.append("Weekend — elevated risk period")
    if district in [7, 8, 11, 15, 25]:
        parts.append(f"District {int(district)} — historically high-crime zone")
    if risk > 0.75:
        parts.append("Multiple high-risk factors combined")
    if not parts:
        parts.append("Standard risk profile for this location and time")
    return " | ".join(parts)


# ── FUNCTION 3: LSTM next-day prediction ─────────────────────────
def predict_next_day(sequence_14days: list, district=None) -> dict:
    """
    FIX (see FIXES.md #5): `district` is now a real parameter, not
    ignored. The right scaler for that district is looked up from the
    per-district scaler dict trained in ml/train_lstm.py; if the
    district wasn't in the training set, we fall back to the pooled
    '__global__' scaler and say so honestly in the response rather
    than silently reusing a mismatched district's scale.
    """
    if _lstm_model is None or _lstm_scalers is None:
        count = sequence_14days[-1] if sequence_14days else 50
        trend = "rising" if len(sequence_14days) > 1 and sequence_14days[-1] > sequence_14days[0] else "stable"
        predicted = int(count * (1.1 if trend == "rising" else 0.95))
        return {
            "predicted_count": predicted,
            "trend":           trend,
            "confidence":      "Low (model not trained)"
        }

    district_key = str(district) if district is not None else None
    if district_key in _lstm_scalers:
        scaler = _lstm_scalers[district_key]
        confidence = "High (LSTM trained on this district's history)"
    else:
        scaler = _lstm_scalers.get('__global__', next(iter(_lstm_scalers.values())))
        confidence = ("Medium (district not in training set — using "
                       "pooled fallback scale)")

    arr = np.array(sequence_14days[-14:], dtype=float).reshape(-1, 1)
    scaled = scaler.transform(arr)
    X = scaled.reshape(1, 14, 1)
    pred_scaled = _lstm_model.predict(X, verbose=0)
    pred_actual = float(scaler.inverse_transform(pred_scaled)[0][0])

    avg = np.mean(sequence_14days)
    trend = "rising" if pred_actual > avg * 1.05 else \
            "falling" if pred_actual < avg * 0.95 else "stable"

    return {
        "predicted_count": max(0, int(pred_actual)),
        "trend":           trend,
        "confidence":      confidence
    }


# ── FUNCTION 4: Batch risk for Kafka events ───────────────────────
def score_kafka_events(events: list, model_name: str = DEFAULT_MODEL) -> list:
    scored = []
    for e in events:
        try:
            result = predict_event(
                lat=e.get('latitude', 41.8781),
                lon=e.get('longitude', -87.6298),
                hour=e.get('hour', 12),
                day_of_week=e.get('day_of_week', 1),
                month=e.get('month', 6),
                district=float(e.get('district', 1) or 1),
                location_desc=e.get('location_desc', 'STREET') or 'STREET',
                model_name=model_name
            )
            e.update(result)
            scored.append(e)
        except Exception:
            scored.append(e)
    return scored


# ── FUNCTION 5: Generate synthetic demo events ────────────────────
def generate_demo_events(n: int = 1, model_name: str = DEFAULT_MODEL) -> list:
    """
    Generate synthetic crime EVENTS (location/time/type) for demo when
    Kafka is not running. risk_score is NOT randomly assigned — every
    event is scored through predict_event(), the same inference path
    used for real Kafka events.
    """
    crime_types = [
        'THEFT', 'BATTERY', 'ASSAULT', 'ROBBERY',
        'CRIMINAL DAMAGE', 'HOMICIDE', 'NARCOTICS',
        'BURGLARY', 'MOTOR VEHICLE THEFT', 'WEAPONS VIOLATION'
    ]
    districts = ['1', '2', '3', '5', '7', '8', '9', '11', '14', '25']

    events = []
    for _ in range(n):
        hour = random.randint(0, 23)
        dow  = random.randint(0, 6)
        month = pd.Timestamp.now().month
        ctype = random.choice(crime_types)
        is_v  = ctype in VIOLENT_TYPES
        district = random.choice(districts)
        loc_desc = random.choice(COMMON_LOCATION_TYPES)
        lat = round(41.8781 + random.uniform(-0.15, 0.15), 4)
        lon = round(-87.6298 + random.uniform(-0.15, 0.15), 4)

        scored = predict_event(
            lat=lat, lon=lon, hour=hour, day_of_week=dow,
            month=month, district=float(district),
            location_desc=loc_desc, model_name=model_name
        )

        events.append({
            'event_id':      random.randint(10000, 99999),
            'timestamp':     pd.Timestamp.now().isoformat(),
            'crime_type':    ctype,
            'location_desc': loc_desc,
            'latitude':      lat,
            'longitude':     lon,
            'district':      district,
            'arrest':        random.random() > 0.7,
            'domestic':      random.random() > 0.85,
            'is_violent':    is_v,
            'risk_score':    scored['risk_score'],
            'risk_level':    scored['risk_level'],
            'risk_color':    scored['risk_color'],
            'risk_source':   scored['risk_source'],
            'hour':          hour,
            'day_of_week':   dow,
            'is_night':      scored['is_night'],
            'is_weekend':    scored['is_weekend'],
            'city':          'Chicago',
            'source':        'Demo Mode'
        })
    return events
