"""
CRIMESCOPE AI — Shared Feature Engineering
Single source of truth for how raw Chicago crime rows become model
features, used by ml/train_xgboost.py, ml/train_lightgbm.py,
ml/train_catboost.py, and ml/predict.py. Keeping this in one place
means the three models are trained on an apples-to-apples feature set
and inference never drifts from training.

Feature set (13 base + 3 geo + 1 location-type = 17 total):
  Latitude, Longitude, district_num, beat_num, ward_num,
  community_area_num, hour, day_of_week, month, is_weekend, is_night,
  hour_sin, hour_cos, month_sin, month_cos, hotspot_dist, loc_desc_risk
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier

VIOLENT_TYPES = [
    'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
    'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
]

FEATURES = [
    'Latitude', 'Longitude',
    'district_num', 'beat_num', 'ward_num', 'community_area_num',
    'hour', 'day_of_week', 'month', 'is_weekend', 'is_night',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'hotspot_dist', 'loc_desc_risk',
]

ENCODERS_PATH = 'ml/feature_encoders.pkl'

# Common Chicago "Location Description" categories, used to populate
# the dashboard's dropdown for the single-event what-if predictor.
COMMON_LOCATION_TYPES = [
    'STREET', 'RESIDENCE', 'APARTMENT', 'SIDEWALK',
    'PARKING LOT/GARAGE', 'ALLEY', 'SMALL RETAIL STORE', 'RESTAURANT',
    'GAS STATION', 'BAR OR TAVERN', 'SCHOOL BUILDING',
    'GROCERY FOOD STORE', 'RESIDENCE-GARAGE', 'RESIDENTIAL YARD',
    'VEHICLE NON-COMMERCIAL', 'PARK PROPERTY', 'HOTEL/MOTEL',
    'CTA BUS/PLATFORM', 'OTHER'
]


def load_clean_csv(csv_path: str) -> pd.DataFrame:
    """Load + minimally clean the raw CSV (real Kaggle export or the
    synthetic stand-in -- both use the same column names)."""
    dtype_map = {'District': 'str', 'Beat': 'str', 'Ward': 'str',
                 'Community Area': 'str'}
    df = pd.read_csv(csv_path, dtype={k: v for k, v in dtype_map.items()})
    df = df.dropna(subset=['Latitude', 'Longitude', 'Primary Type'])

    raw_dates = df['Date'].copy()
    df['Date'] = pd.to_datetime(
        raw_dates, format='%m/%d/%Y %I:%M:%S %p', errors='coerce'
    )
    if df['Date'].isna().any():
        mask = df['Date'].isna()
        df.loc[mask, 'Date'] = pd.to_datetime(raw_dates[mask], errors='coerce')
    df = df.dropna(subset=['Date'])

    if 'Location Description' not in df.columns:
        df['Location Description'] = 'OTHER'
    df['Location Description'] = df['Location Description'].fillna('OTHER')

    df['is_violent'] = df['Primary Type'].isin(VIOLENT_TYPES).astype(int)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['hour']         = df['Date'].dt.hour
    df['day_of_week']  = df['Date'].dt.dayofweek
    df['month']        = df['Date'].dt.month
    df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
    df['is_night']     = ((df['hour'] >= 20) | (df['hour'] <= 6)).astype(int)
    df['hour_sin']  = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']  = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    return df


def _num(series):
    return pd.to_numeric(series, errors='coerce').fillna(0)


def fit_encoders(train_df: pd.DataFrame, n_hotspot_clusters: int = 15) -> dict:
    """
    Fits everything that needs to be learned from TRAINING data only
    (no leakage into test / no leakage into the model's own target):
      - hotspot KMeans (fit on train violent-crime lat/lon)
      - geo lookup KNNs: lat/lon -> beat/ward/community_area, so the
        dashboard's what-if predictor can supply these for ANY
        lat/lon the user types in, not just ones seen in training
      - Location Description -> smoothed target-encoded violent risk
    """
    df = train_df.copy()
    df['district_num'] = _num(df['District'])
    for col, src in [('beat_num', 'Beat'), ('ward_num', 'Ward'),
                      ('community_area_num', 'Community Area')]:
        if src in df.columns:
            df[col] = _num(df[src])
        else:
            df[col] = 0.0

    # ── spatial hotspot clusters (violent locations only) ───────────
    violent_locs = df.loc[df['is_violent'] == 1, ['Latitude', 'Longitude']]
    n_sample = min(20_000, len(violent_locs))
    kmeans = KMeans(n_clusters=n_hotspot_clusters, random_state=42, n_init=5)
    kmeans.fit(violent_locs.sample(n_sample, random_state=1).values)

    # ── geo lookup: lat/lon -> beat/ward/community_area ──────────────
    geo_sample = df.sample(min(50_000, len(df)), random_state=2)
    geo_X = geo_sample[['Latitude', 'Longitude']].values
    geo_knn = {}
    for col in ['beat_num', 'ward_num', 'community_area_num']:
        knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
        knn.fit(geo_X, geo_sample[col].values)
        geo_knn[col] = knn

    # ── location description -> smoothed target-encoded risk ─────────
    global_mean = df['is_violent'].mean()
    grp = df.groupby('Location Description')['is_violent'].agg(['mean', 'count'])
    m = 50  # smoothing strength: categories with few samples pull toward global mean
    smoothed = (grp['mean'] * grp['count'] + global_mean * m) / (grp['count'] + m)
    loc_desc_map = smoothed.to_dict()

    return {
        'kmeans': kmeans,
        'geo_knn': geo_knn,
        'loc_desc_map': loc_desc_map,
        'global_mean': float(global_mean),
        'n_hotspot_clusters': n_hotspot_clusters,
    }


def save_encoders(encoders: dict, path: str = ENCODERS_PATH):
    joblib.dump(encoders, path)


def load_encoders(path: str = ENCODERS_PATH) -> dict:
    return joblib.load(path)


def apply_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Applies fitted encoders to ANY dataframe (train, test, or a
    single-row inference frame) to produce the final FEATURES columns."""
    df = df.copy()
    df['district_num'] = _num(df.get('District', pd.Series(dtype=str)))

    have_beat = 'Beat' in df.columns and df['Beat'].notna().any()
    have_ward = 'Ward' in df.columns and df['Ward'].notna().any()
    have_ca   = 'Community Area' in df.columns and df['Community Area'].notna().any()

    lat_lon = df[['Latitude', 'Longitude']].values
    df['beat_num'] = _num(df['Beat']) if have_beat else \
        encoders['geo_knn']['beat_num'].predict(lat_lon)
    df['ward_num'] = _num(df['Ward']) if have_ward else \
        encoders['geo_knn']['ward_num'].predict(lat_lon)
    df['community_area_num'] = _num(df['Community Area']) if have_ca else \
        encoders['geo_knn']['community_area_num'].predict(lat_lon)

    df['hotspot_dist'] = encoders['kmeans'].transform(lat_lon).min(axis=1)

    loc_desc = df.get('Location Description', pd.Series(['OTHER'] * len(df)))
    loc_desc = loc_desc.fillna('OTHER')
    df['loc_desc_risk'] = loc_desc.map(encoders['loc_desc_map']) \
        .fillna(encoders['global_mean'])

    return df


METRICS_PATH = 'ml/model_metrics.json'


def save_model_metrics(model_key: str, metrics: dict, path: str = METRICS_PATH):
    """Merges this model's metrics into the shared ml/model_metrics.json
    (keyed by model_key: 'xgboost' | 'lightgbm' | 'catboost') without
    clobbering the other two models' entries."""
    import json
    all_metrics = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                all_metrics = json.load(f)
        except Exception:
            all_metrics = {}
    all_metrics[model_key] = metrics
    with open(path, 'w') as f:
        json.dump(all_metrics, f, indent=2)


def load_all_model_metrics(path: str = METRICS_PATH) -> dict:
    import json
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}
def build_feature_row(lat, lon, hour, day_of_week, month, district=0.0,
                       location_desc='STREET', encoders=None) -> dict:
    """Builds a single-row feature dict for live/what-if inference."""
    if encoders is None:
        encoders = load_encoders()
    row = {
        'Latitude': lat, 'Longitude': lon, 'District': str(district),
        'Location Description': location_desc,
        'hour': hour, 'day_of_week': day_of_week, 'month': month,
        'is_weekend': int(day_of_week >= 5),
        'is_night':   int(hour >= 20 or hour <= 6),
        'hour_sin':  np.sin(2 * np.pi * hour / 24),
        'hour_cos':  np.cos(2 * np.pi * hour / 24),
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12),
    }
    single = pd.DataFrame([row])
    single = apply_encoders(single, encoders)
    return {c: single.iloc[0][c] for c in FEATURES}
