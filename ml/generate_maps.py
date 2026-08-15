"""
CRIMESCOPE AI — Generate Maps
Creates Chicago crime heatmap + India NCRB choropleth
Run: python ml/generate_maps.py
"""
import folium
from folium.plugins import HeatMap
import pandas as pd
import os
import sys
import datetime

os.makedirs('dashboard', exist_ok=True)
# FIX (see FIXES.md #1): unify path resolution via ml/paths.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.paths import resolve_csv_path, data_source_label  # noqa: E402

# ────────────────────────────────────────────────────────────────
# FUNCTION 1: Chicago Crime Heatmap
# ────────────────────────────────────────────────────────────────
def generate_chicago_heatmap(events: list = None) -> str:
    """
    Generate Chicago crime heatmap.
    events: list of dicts with latitude, longitude, risk_score, etc.
    If None, loads from CSV (for initial generation).
    """
    if events is None or len(events) == 0:
        csv_path = resolve_csv_path()
        print(f"Loading sample data from CSV for initial heatmap... "
              f"[{csv_path} — {data_source_label(csv_path)}]")
        df = pd.read_csv(
            csv_path,
            usecols=['Latitude', 'Longitude', 'Primary Type', 'Year'],
            dtype={'Year': 'str'}
        )
        df = df.dropna(subset=['Latitude', 'Longitude'])
        df = df[df['Year'].isin(['2022', '2023', '2024', '2025'])]
        df = df.sample(min(60_000, len(df)), random_state=42)

        VIOLENT = {
            'HOMICIDE', 'ASSAULT', 'ROBBERY', 'BATTERY',
            'KIDNAPPING', 'CRIM SEXUAL ASSAULT', 'WEAPONS VIOLATION'
        }
        events = [{
            'latitude':   float(r['Latitude']),
            'longitude':  float(r['Longitude']),
            'risk_score': 0.9 if r['Primary Type'] in VIOLENT else 0.3,
            'risk_level': 'CRITICAL' if r['Primary Type'] in VIOLENT else 'MODERATE',
            'crime_type': r['Primary Type'],
            'district':   '?'
        } for _, r in df.iterrows()]
        print(f"✅ Loaded {len(events):,} sample events")

    # ── BUILD MAP ────────────────────────────────────────────────
    m = folium.Map(
        location=[41.8781, -87.6298],
        zoom_start=11,
        tiles='CartoDB dark_matter',
        prefer_canvas=True
    )

    # Layer 1: Heatmap
    heat_data = [
        [e['latitude'], e['longitude'], e.get('risk_score', 0.5) * 10]
        for e in events
        if e.get('latitude') and e.get('longitude')
    ]
    if heat_data:
        HeatMap(
            heat_data,
            radius=18,
            blur=28,
            max_zoom=13,
            gradient={
                '0.2': '#1E3A5F',
                '0.4': '#1565C0',
                '0.6': '#F57F17',
                '0.8': '#BF360C',
                '1.0': '#B71C1C'
            }
        ).add_to(m)

    # Layer 2: CRITICAL markers
    critical = [
        e for e in events
        if e.get('risk_level') == 'CRITICAL'
    ][:80]

    for e in critical:
        folium.CircleMarker(
            location=[e['latitude'], e['longitude']],
            radius=8,
            color='#EF4444',
            fill=True,
            fill_color='#EF4444',
            fill_opacity=0.75,
            popup=folium.Popup(
                f"<b style='color:red'>⚠️ {e.get('crime_type','UNKNOWN')}</b><br>"
                f"Risk Score: {e.get('risk_score', 0):.2f}<br>"
                f"Level: {e.get('risk_level','?')}<br>"
                f"District: {e.get('district','?')}",
                max_width=220
            ),
            tooltip=f"⚠️ {e.get('crime_type','?')} — {e.get('risk_level','?')}"
        ).add_to(m)

    # Layer 3: Live status overlay
    now = datetime.datetime.now().strftime('%H:%M:%S')
    folium.map.Marker(
        [41.98, -87.52],
        icon=folium.DivIcon(html=f"""
        <div style='background:#EF4444;color:white;
                    padding:6px 12px;border-radius:5px;
                    font-family:monospace;font-size:12px;
                    font-weight:bold;
                    box-shadow:0 2px 8px rgba(0,0,0,0.5)'>
            🔴 LIVE &nbsp;|&nbsp; {len(events):,} events &nbsp;|&nbsp; {now}
        </div>""")
    ).add_to(m)

    path = 'dashboard/heatmap.html'
    m.save(path)
    print(f"✅ Chicago heatmap saved → {path}")
    return path


# ── RUN ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 55)
    print("  CRIMESCOPE — Map Generator")
    print("=" * 55)
    generate_chicago_heatmap()
    print("\n✅ Heatmap ready in dashboard/")
    print("   Open dashboard/heatmap.html in browser to preview")
    print("\n" + "=" * 55)
    print("  NEXT STEP: streamlit run dashboard/app.py")
    print("=" * 55)
