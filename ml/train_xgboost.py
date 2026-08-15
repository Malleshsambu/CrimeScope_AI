"""
CRIMESCOPE AI — Train XGBoost Crime Classifier
Uses the shared feature engineering pipeline in ml/feature_engineering.py
(same features LightGBM and CatBoost train on, for a fair comparison).
Run: python ml/train_xgboost.py
Target: ROC-AUC > 0.78
"""
import os
import sys
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.feature_engineering import (  # noqa: E402
    load_clean_csv, add_time_features, fit_encoders, apply_encoders,
    save_encoders, FEATURES, save_model_metrics
)

os.makedirs('ml', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("=" * 55)
print("  CRIMESCOPE — XGBoost Crime Classifier")
print("=" * 55)

from ml.paths import resolve_csv_path, data_source_label  # noqa: E402
CSV_PATH = resolve_csv_path()
print(f"Data source: {CSV_PATH}  [{data_source_label(CSV_PATH)}]")

if not os.path.exists(CSV_PATH):
    print(f"\n⚠️  {CSV_PATH} not found — generating a synthetic "
          f"Chicago-shaped dataset instead (see ml/generate_training_data.py).")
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

violent_count = df['is_violent'].sum()
print(f"   Violent:     {violent_count:>10,}  ({violent_count/len(df)*100:.1f}%)")
print(f"   Non-violent: {len(df)-violent_count:>10,}  ({(1-violent_count/len(df))*100:.1f}%)")

N_SAMPLE = min(500_000, len(df))
print(f"\nSampling {N_SAMPLE:,} rows for training...")
df_s = df.sample(N_SAMPLE, random_state=42)
train_df, test_df = train_test_split(
    df_s, test_size=0.2, random_state=42, stratify=df_s['is_violent']
)
print(f"   Train: {len(train_df):,}  |  Test: {len(test_df):,}")

# ── FEATURE ENCODERS (shared across all 3 models) ────────────────
# Fit ONCE here (if not already fit), reused by LightGBM/CatBoost
# scripts so all three models see an identical feature set.
print("\nFitting feature encoders (hotspot clusters, geo lookup, "
      "location-type risk)...")
encoders = fit_encoders(train_df, n_hotspot_clusters=15)
save_encoders(encoders)
print("✅ ml/feature_encoders.pkl saved (shared by all 3 models)")

train_f = apply_encoders(train_df, encoders)
test_f  = apply_encoders(test_df, encoders)

X_train, y_train = train_f[FEATURES], train_f['is_violent']
X_test,  y_test  = test_f[FEATURES],  test_f['is_violent']

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
computed_spw = neg / pos
print(f"   Class ratio (neg/pos): {computed_spw:.2f}  <- scale_pos_weight")

# ── TRAIN XGBOOST ─────────────────────────────────────────────
print("\nTraining XGBoost... (~3-5 minutes)")

model = xgb.XGBClassifier(
    n_estimators=600,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=1.5,
    scale_pos_weight=computed_spw,
    eval_metric='auc',
    tree_method='hist',
    early_stopping_rounds=40,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

# ── EVALUATE ──────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, y_pred) * 100
auc = roc_auc_score(y_test, y_proba)

print(f"\n{'='*55}")
print(f"  XGBoost — Accuracy: {acc:.2f}%  |  ROC-AUC: {auc:.4f}")
print(f"{'='*55}")
print(classification_report(y_test, y_pred, target_names=['Non-violent', 'Violent']))

if auc < 0.78:
    print(f"⚠️  ROC-AUC {auc:.4f} is below the 0.78 target.")
else:
    print(f"✅ ROC-AUC {auc:.4f} clears the 0.78 target.")

# ── SHAP + FEATURE IMPORTANCE ────────────────────────────────────
print("Generating SHAP chart...")
plt.style.use('dark_background')
explainer   = shap.TreeExplainer(model)
shap_sample = X_test.sample(min(2000, len(X_test)), random_state=42)
shap_values = explainer.shap_values(shap_sample)
shap.summary_plot(shap_values, shap_sample, feature_names=FEATURES, show=False)
plt.title('SHAP Feature Importance — XGBoost', fontsize=12, pad=10)
plt.tight_layout()
plt.savefig('plots/shap_importance_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

import pandas as pd
fig, ax = plt.subplots(figsize=(9, 5))
pd.Series(model.feature_importances_, index=FEATURES).sort_values().plot(
    kind='barh', ax=ax, color='#EF4444', alpha=0.85
)
ax.set_title('XGBoost Feature Importance', fontsize=12, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.set_ylabel('Feature')
plt.tight_layout()
plt.savefig('plots/feature_importance_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ plots saved")

# ── SAVE MODEL + METRICS ─────────────────────────────────────────
joblib.dump(model, 'ml/xgboost_crime.pkl')
joblib.dump(FEATURES, 'ml/feature_names.pkl')

save_model_metrics('xgboost', {
    "model_type":       "XGBoost (XGBClassifier)",
    "roc_auc":          round(float(auc), 4),
    "accuracy":         round(float(acc), 2),
    "n_train":          int(len(X_train)),
    "n_test":           int(len(X_test)),
    "features":         FEATURES,
    "data_source":      data_source,
    "scale_pos_weight": round(float(computed_spw), 3),
    "trained_at":       datetime.now(timezone.utc).isoformat(),
})

print("\n✅ ml/xgboost_crime.pkl saved")
print("✅ ml/model_metrics.json updated (key: 'xgboost')")
print("\n" + "=" * 55)
print("  NEXT: python ml/train_lightgbm.py")
print("        python ml/train_catboost.py")
print("=" * 55)
