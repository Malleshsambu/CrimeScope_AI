"""
CRIMESCOPE AI — Step 1: Explore Chicago Dataset
Run: python explore.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

os.makedirs('plots', exist_ok=True)
# FIX (see FIXES.md #1): unify path resolution via ml/paths.py instead
# of hardcoding '~/crimescope/data/...' (see CrimeScope/FIXES.md).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml.paths import resolve_csv_path, data_source_label  # noqa: E402
CSV = resolve_csv_path()
print(f"Data source: {CSV}  [{data_source_label(CSV)}]")

print("=" * 55)
print("  CRIMESCOPE AI — Data Exploration")
print("=" * 55)
print("Loading dataset... (~30 seconds)\n")

df = pd.read_csv(CSV, dtype={'District': 'str', 'Beat': 'str'})
print(f"Total rows    : {len(df):,}")
print(f"Total columns : {len(df.columns)}")

# Parse dates
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['hour']        = df['Date'].dt.hour
df['day_of_week'] = df['Date'].dt.dayofweek
df['month']       = df['Date'].dt.month
df['year']        = df['Date'].dt.year
df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)
df['is_night']    = ((df['hour'] >= 20) | (df['hour'] <= 6)).astype(int)

print(f"\nDate range    : {df['Date'].min()} → {df['Date'].max()}")

# Missing
missing_lat = df['Latitude'].isna().sum()
print(f"Valid coords  : {len(df) - missing_lat:,}  |  Missing: {missing_lat:,}")

print("\n--- TOP 15 CRIME TYPES ---")
print(df['Primary Type'].value_counts().head(15).to_string())

# Clean and save
df_clean = df.dropna(subset=['Latitude', 'Longitude', 'Primary Type', 'Date'])
df_clean = df_clean.copy()
df_clean['district_num'] = pd.to_numeric(df_clean['District'], errors='coerce').fillna(0)

VIOLENT = ['HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
           'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION']
df_clean['is_violent'] = df_clean['Primary Type'].isin(VIOLENT).astype(int)

df_clean.to_csv('data/chicago_clean.csv', index=False)
print(f"\n✅ Saved clean CSV: data/chicago_clean.csv ({len(df_clean):,} rows)")

# ── CHARTS ──────────────────────────────────────────────────────
plt.style.use('dark_background')
R = '#EF4444'
O = '#F97316'
B = '#3B82F6'

# 1. By hour
fig, ax = plt.subplots(figsize=(12, 4))
h = df_clean.groupby('hour').size()
ax.bar(h.index, h.values, color=R, alpha=0.85, width=0.7)
ax.set(title='Crimes by Hour of Day', xlabel='Hour', ylabel='Incidents')
ax.set_xticks(range(24))
plt.tight_layout()
plt.savefig('plots/crime_by_hour.png', dpi=150)
plt.close()

# 2. By year
fig, ax = plt.subplots(figsize=(12, 4))
y = df_clean.groupby('year').size()
ax.plot(y.index, y.values, color=R, lw=2.5, marker='o', ms=5)
ax.fill_between(y.index, y.values, alpha=0.15, color=R)
ax.set(title='Chicago Crime Count by Year', xlabel='Year', ylabel='Crimes')
plt.tight_layout()
plt.savefig('plots/crime_by_year.png', dpi=150)
plt.close()

# 3. Top crime types
fig, ax = plt.subplots(figsize=(10, 6))
tc = df_clean['Primary Type'].value_counts().head(12)
ax.barh(tc.index[::-1], tc.values[::-1], color=R, alpha=0.85)
ax.set(title='Top 12 Crime Types', xlabel='Incidents')
plt.tight_layout()
plt.savefig('plots/crime_types.png', dpi=150)
plt.close()

# 4. By day
fig, ax = plt.subplots(figsize=(9, 4))
days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
d = df_clean.groupby('day_of_week').size()
cols = [R if i >= 5 else O for i in range(7)]
ax.bar(days, d.values, color=cols, alpha=0.9)
ax.set(title='Crime by Day of Week (Red=Weekend)')
plt.tight_layout()
plt.savefig('plots/crime_by_day.png', dpi=150)
plt.close()

# 5. Violent pie
fig, ax = plt.subplots(figsize=(6, 6))
vc = df_clean['is_violent'].value_counts()
ax.pie(vc.values, labels=['Non-Violent', 'Violent'],
       colors=[B, R], autopct='%1.1f%%', startangle=90)
ax.set_title('Violent vs Non-Violent')
plt.savefig('plots/violent_ratio.png', dpi=150)
plt.close()

# 6. Hourly violent vs non-violent
fig, ax = plt.subplots(figsize=(12, 4))
viol_h  = df_clean[df_clean['is_violent'] == 1].groupby('hour').size()
nviol_h = df_clean[df_clean['is_violent'] == 0].groupby('hour').size()
ax.plot(viol_h.index,  viol_h.values,  color=R, lw=2, label='Violent')
ax.plot(nviol_h.index, nviol_h.values, color=B, lw=2, label='Non-Violent')
ax.set(title='Violent vs Non-Violent by Hour', xlabel='Hour', ylabel='Incidents')
ax.legend()
plt.tight_layout()
plt.savefig('plots/violent_by_hour.png', dpi=150)
plt.close()

print("✅ 6 charts saved to plots/")
print("\n" + "=" * 55)
print("  NEXT STEP: python ml/train_xgboost.py")
print("=" * 55)
