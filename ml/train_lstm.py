"""
CRIMESCOPE AI — Train LSTM Temporal Hotspot Predictor
14-day sequences → predict next day crime count per district
Run: python ml/train_lstm.py
Expected: runs in 8-12 minutes

============================================================
FIX (see FIXES.md #5/#6): this used to train on ONLY District 8's
daily counts, with a single MinMaxScaler fit on District 8's own
range. The dashboard, however, offers a district picker
([1, 2, 3, 5, 7, 8, 11, 14, 25]) that implied a per-district
forecast -- selecting a different district silently still ran
District 8's model/scaler on whatever numbers were typed in, which
is not a valid forecast for a district with a very different crime
volume.

Fix: train on ALL districts the dashboard exposes. Each district
gets its OWN MinMaxScaler (fit on that district's own count range),
sequences are normalized per-district BEFORE being pooled into one
training set. This is the standard way to train a single shared
LSTM across series with very different magnitudes (e.g. multi-store
demand forecasting): the network learns the shared SHAPE of crime
trends (weekly cycles, momentum, mean reversion) while each series'
scale is normalized away before/after the network sees it. The
result is one model file, ml/lstm_hotspot.h5, but a DICT of scalers
(ml/lstm_scalers.pkl, keyed by district) instead of one global
scaler -- so predict.py can pick the right scaler for whichever
district the dashboard user actually selected.
"""
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
import sys

os.makedirs('ml', exist_ok=True)
os.makedirs('plots', exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.paths import resolve_csv_path, data_source_label  # noqa: E402

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

print("=" * 55)
print("  CRIMESCOPE — LSTM Hotspot Predictor")
print("=" * 55)

# Same district list the Streamlit dashboard's district picker offers
# (dashboard/app.py, LSTM tab) -- keep these in sync.
DASHBOARD_DISTRICTS = ['1', '2', '3', '5', '7', '8', '11', '14', '25']

# ── 1. LOAD + AGGREGATE ──────────────────────────────────────────
CSV_PATH = resolve_csv_path()
print(f"\nData source: {CSV_PATH}  [{data_source_label(CSV_PATH)}]")
if not os.path.exists(CSV_PATH):
    print(f"⚠️  {CSV_PATH} not found. Run ml/train_xgboost.py first "
          "(it creates a synthetic dataset if the real CSV is missing), "
          "or place the Kaggle CSV at data/Crimes_-_2001_to_Present.csv.")
    sys.exit(1)

print("Loading and aggregating data...")
df = pd.read_csv(CSV_PATH, dtype={'District': 'str'})
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date', 'District'])

# Daily crime count per district
df['date_only'] = df['Date'].dt.date
daily = df.groupby(['date_only', 'District']).size().reset_index()
daily.columns = ['date', 'district', 'count']
daily = daily.sort_values(['district', 'date']).reset_index(drop=True)

print(f"✅ Daily aggregations: {len(daily):,} rows")
print(f"   Districts available: {daily['district'].nunique()}")

# ── 2. SEQUENCE BUILDER ──────────────────────────────────────────
SEQ_LEN = 14   # 14 days → predict day 15

def make_sequences(series, seq_len):
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len])
    return np.array(X), np.array(y)

# ── Per-district scaling, then pool sequences from every district ──
scalers = {}
X_all, y_all = [], []
trained_districts = []

for dist in DASHBOARD_DISTRICTS:
    counts = daily[daily['district'] == dist]['count'].values.reshape(-1, 1)
    if len(counts) < SEQ_LEN + 10:
        print(f"   District {dist}: only {len(counts)} daily records, "
              f"skipping (need >= {SEQ_LEN + 10}).")
        continue

    dist_scaler = MinMaxScaler()
    counts_scaled = dist_scaler.fit_transform(counts)
    scalers[dist] = dist_scaler

    X_d, y_d = make_sequences(counts_scaled, SEQ_LEN)
    X_all.append(X_d)
    y_all.append(y_d)
    trained_districts.append(dist)
    print(f"   District {dist}: {len(counts)} daily records -> "
          f"{len(X_d)} sequences")

if not scalers:
    print("❌ No district had enough data to train on. Aborting.")
    sys.exit(1)

# Fallback scaler used by predict.py when a requested district wasn't
# in the training set (fit on the pooled/global count distribution).
global_scaler = MinMaxScaler()
global_scaler.fit(daily['count'].values.reshape(-1, 1))
scalers['__global__'] = global_scaler

joblib.dump(scalers, 'ml/lstm_scalers.pkl')
print(f"\n✅ ml/lstm_scalers.pkl saved "
      f"({len(trained_districts)} per-district scalers + 1 global fallback)")

X = np.concatenate(X_all, axis=0)
y = np.concatenate(y_all, axis=0)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Shuffle across districts before the train/val split so validation
# isn't just "the last district in the list".
rng = np.random.default_rng(42)
perm = rng.permutation(len(X))
X, y = X[perm], y[perm]

split   = int(len(X) * 0.8)
X_train = X[:split]
X_val   = X[split:]
y_train = y[:split]
y_val   = y[split:]

print(f"\n   Trained on districts: {trained_districts}")
print(f"   Total sequences (all districts pooled): {len(X)}")
print(f"   Train sequences: {len(X_train)}")
print(f"   Val sequences:   {len(X_val)}")

# ── 3. MODEL ─────────────────────────────────────────────────────
print("\nBuilding LSTM model...")
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQ_LEN, 1)),
    Dropout(0.2),
    BatchNormalization(),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    BatchNormalization(),
    LSTM(32),
    Dropout(0.1),
    Dense(16, activation='relu'),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)
model.summary()

# ── 4. TRAIN ─────────────────────────────────────────────────────
print("\nTraining... (~8-12 minutes)")
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'ml/lstm_best.h5',
        save_best_only=True,
        monitor='val_loss',
        verbose=0
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── 5. TRAINING CHART ────────────────────────────────────────────
plt.style.use('dark_background')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'],     label='Train Loss', color='#EF4444', lw=2)
axes[0].plot(history.history['val_loss'], label='Val Loss',   color='#3B82F6', lw=2)
axes[0].set_title('LSTM Training Loss', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE Loss')
axes[0].legend()

axes[1].plot(history.history['mae'],     label='Train MAE', color='#F97316', lw=2)
axes[1].plot(history.history['val_mae'], label='Val MAE',   color='#22C55E', lw=2)
axes[1].set_title('LSTM Training MAE', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE')
axes[1].legend()

plt.tight_layout()
plt.savefig('plots/lstm_training.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ plots/lstm_training.png saved")

# ── 6. PREDICTION SAMPLE ─────────────────────────────────────────
# Show what prediction looks like. Validation set is now pooled across
# districts (each sequence was scaled by its OWN district's scaler
# before pooling), so we inverse-transform each val point with the
# district-8 scaler purely for a representative illustrative chart --
# the actual per-district accuracy is what matters for the model, and
# each district's own scaler is used correctly at inference time in
# ml/predict.py.
illustrative_scaler = scalers.get('8', scalers[trained_districts[0]])
y_pred_scaled = model.predict(X_val[:30])
y_pred_actual = illustrative_scaler.inverse_transform(y_pred_scaled)
y_true_actual = illustrative_scaler.inverse_transform(y_val[:30].reshape(-1, 1))

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(y_true_actual, color='#3B82F6', lw=2, label='Actual')
ax.plot(y_pred_actual, color='#EF4444', lw=2, label='Predicted', linestyle='--')
ax.set_title('LSTM Prediction vs Actual (illustrative sample, pooled validation set)',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Days')
ax.set_ylabel('Daily Crime Count (approx., rescaled with one district\'s scaler)')
ax.legend()
plt.tight_layout()
plt.savefig('plots/lstm_prediction.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ plots/lstm_prediction.png saved")

# ── 7. SAVE ──────────────────────────────────────────────────────
model.save('ml/lstm_hotspot.h5')
print("✅ ml/lstm_hotspot.h5 saved")
print("✅ ml/lstm_scalers.pkl saved (per-district + global fallback)")

print("\n" + "=" * 55)
print("  NEXT STEP: python ml/generate_maps.py")
print("=" * 55)
