"""
CRIMESCOPE AI — Train LightGBM Crime Classifier
Uses the exact same shared features as XGBoost/CatBoost (ml/feature_engineering.py)
for a fair 3-way model comparison on the dashboard.
Run: python ml/train_lightgbm.py
Target: ROC-AUC > 0.78

Note: run ml/train_xgboost.py FIRST at least once so ml/feature_encoders.pkl
exists — if it's missing this script fits its own encoders instead, but
running xgboost first keeps all 3 models on identical encoders.
"""
import os
import sys
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.feature_engineering import (  # noqa: E402
    load_clean_csv, add_time_features, fit_encoders, apply_encoders,
    save_encoders, load_encoders, FEATURES, save_model_metrics, ENCODERS_PATH
)

os.makedirs('ml', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("=" * 55)
print("  CRIMESCOPE — LightGBM Crime Classifier")
print("=" * 55)

from ml.paths import resolve_csv_path, data_source_label  # noqa: E402
CSV_PATH = resolve_csv_path()
print(f"Data source: {CSV_PATH}  [{data_source_label(CSV_PATH)}]")

if not os.path.exists(CSV_PATH):
    print(f"\n⚠️  {CSV_PATH} not found — generating a synthetic "
          f"Chicago-shaped dataset instead.")
    from generate_training_data import generate
    os.makedirs('data', exist_ok=True)
    generate().to_csv(CSV_PATH, index=False)
    data_source = "synthetic"
else:
    # FIX (see FIXES.md #9): this used to be hardcoded to
    # "real_chicago_csv" even when CSV_PATH was actually the Gold
    # export, so model_metrics.json silently misreported the data
    # source. Now derived from the actual resolved path.
    data_source = data_source_label(CSV_PATH)

print("\nLoading + cleaning data...")
df = load_clean_csv(CSV_PATH)
df = add_time_features(df)
print(f"✅ Clean rows: {len(df):,}  (source: {data_source})")

N_SAMPLE = min(500_000, len(df))
df_s = df.sample(N_SAMPLE, random_state=42)
train_df, test_df = train_test_split(
    df_s, test_size=0.2, random_state=42, stratify=df_s['is_violent']
)
print(f"   Train: {len(train_df):,}  |  Test: {len(test_df):,}")

# Reuse the shared encoders fit by train_xgboost.py if present, so all
# 3 models train/compare on IDENTICAL features. Otherwise fit fresh.
if os.path.exists(ENCODERS_PATH):
    print(f"\n✅ Reusing shared encoders from {ENCODERS_PATH}")
    encoders = load_encoders()
    shared_encoders_used = True
else:
    print(f"\n⚠️  {ENCODERS_PATH} not found — fitting encoders here "
          f"(run train_xgboost.py first to share encoders across all 3 models)")
    encoders = fit_encoders(train_df, n_hotspot_clusters=15)
    save_encoders(encoders)
    shared_encoders_used = False

train_f = apply_encoders(train_df, encoders)
test_f  = apply_encoders(test_df, encoders)

X_train, y_train = train_f[FEATURES], train_f['is_violent']
X_test,  y_test  = test_f[FEATURES],  test_f['is_violent']

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
computed_spw = neg / pos
print(f"   Class ratio (neg/pos): {computed_spw:.2f}  <- scale_pos_weight")

# ── TRAIN LIGHTGBM ─────────────────────────────────────────────
print("\nTraining LightGBM... (~1-3 minutes, faster than XGBoost)")

model = lgb.LGBMClassifier(
    n_estimators=800,
    max_depth=8,
    num_leaves=63,
    learning_rate=0.04,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=30,
    reg_lambda=1.5,
    scale_pos_weight=computed_spw,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric='auc',
    callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False),
               lgb.log_evaluation(period=100)]
)

# ── EVALUATE ──────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, y_pred) * 100
auc = roc_auc_score(y_test, y_proba)

print(f"\n{'='*55}")
print(f"  LightGBM — Accuracy: {acc:.2f}%  |  ROC-AUC: {auc:.4f}")
print(f"{'='*55}")
print(classification_report(y_test, y_pred, target_names=['Non-violent', 'Violent']))

if auc < 0.78:
    print(f"⚠️  ROC-AUC {auc:.4f} is below the 0.78 target.")
else:
    print(f"✅ ROC-AUC {auc:.4f} clears the 0.78 target.")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(9, 5))
pd.Series(model.feature_importances_, index=FEATURES).sort_values().plot(
    kind='barh', ax=ax, color='#22C55E', alpha=0.85
)
ax.set_title('LightGBM Feature Importance', fontsize=12, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.set_ylabel('Feature')
plt.tight_layout()
plt.savefig('plots/feature_importance_lightgbm.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ plots/feature_importance_lightgbm.png saved")

# ── SAVE MODEL + METRICS ─────────────────────────────────────────
joblib.dump(model, 'ml/lightgbm_crime.pkl')

save_model_metrics('lightgbm', {
    "model_type":       "LightGBM (LGBMClassifier)",
    "roc_auc":          round(float(auc), 4),
    "accuracy":         round(float(acc), 2),
    "n_train":          int(len(X_train)),
    "n_test":           int(len(X_test)),
    "features":         FEATURES,
    "data_source":      data_source,
    "shared_encoders_used": shared_encoders_used,  # FIX (see FIXES.md #7):
                                            # False here means this model did NOT
                                            # share XGBoost's encoders, so the 3-way
                                            # comparison is not apples-to-apples --
                                            # now recorded instead of only printed.
    "scale_pos_weight": round(float(computed_spw), 3),
    "trained_at":       datetime.now(timezone.utc).isoformat(),
})

print("\n✅ ml/lightgbm_crime.pkl saved")
print("✅ ml/model_metrics.json updated (key: 'lightgbm')")
