"""
CRIMESCOPE AI — Streamlit Dashboard
Real-Time Urban Crime Intelligence & Predictive Policing Platform
Run: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import time
import datetime
import random
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.predict import (
    predict_event, predict_event_all_models, generate_demo_events,
    get_risk_color, get_risk_level,
    load_models, VIOLENT_TYPES, get_model_metrics,
    get_available_models, DEFAULT_MODEL
)
from ml.feature_engineering import COMMON_LOCATION_TYPES

def _fmt_metric(val, suffix="", ndigits=4):
    """Format a metric value from ml/model_metrics.json, or show a
    placeholder if the model hasn't been trained yet."""
    if val is None:
        return "— (run `python ml/train_xgboost.py`)"
    return f"{round(val, ndigits)}{suffix}"
from ml.generate_maps import generate_chicago_heatmap
# FIX (see FIXES.md #9): the dashboard's EDA/stats charts used to
# hardcode 'data/Crimes_-_2001_to_Present.csv' directly, bypassing
# the medallion pipeline entirely -- the same gap that existed in the
# training scripts. Now uses the same shared resolver, so the
# dashboard reads from the Gold export when the batch pipeline has
# been run (--with-hive), and the UI tells the user which source is
# actually active instead of it being invisible.
from ml.paths import resolve_csv_path, data_source_label

# ── PAGE CONFIG ──────────────────────────────────────────────────
st.set_page_config(
    page_title="CrimeScope AI",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
  /* Dark theme overall */
  .stApp { background-color: #0A0A0A; color: #E5E7EB; }

  /* Hide Streamlit default elements */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header { visibility: hidden; }

  /* Metric cards */
  div[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 12px 16px;
  }
  div[data-testid="metric-container"] label {
    color: #9CA3AF !important;
    font-size: 11px !important;
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
  }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #F9FAFB !important;
    font-size: 28px !important;
    font-weight: 700 !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #0D1117 !important;
    border-right: 1px solid #1F2937;
  }
  section[data-testid="stSidebar"] * { color: #E5E7EB !important; }

  /* Event feed items */
  .event-critical {
    background: rgba(239,68,68,0.1);
    border-left: 3px solid #EF4444;
    border-radius: 0 8px 8px 0;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-family: monospace;
    font-size: 12px;
  }
  .event-high {
    background: rgba(249,115,22,0.08);
    border-left: 3px solid #F97316;
    border-radius: 0 8px 8px 0;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-family: monospace;
    font-size: 12px;
  }
  .event-moderate {
    background: rgba(234,179,8,0.06);
    border-left: 3px solid #EAB308;
    border-radius: 0 8px 8px 0;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-family: monospace;
    font-size: 12px;
  }

  /* Section headers */
  .section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #6B7280;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid #1F2937;
  }

  /* Alert banner */
  .alert-banner {
    background: linear-gradient(135deg, #7F1D1D, #991B1B);
    border: 1px solid #EF4444;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 12px;
    font-family: monospace;
    font-size: 13px;
    color: #FCA5A5;
    font-weight: 600;
  }

  /* Live indicator */
  .live-badge {
    display: inline-block;
    background: #EF4444;
    color: white;
    font-family: monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 4px;
    letter-spacing: 0.1em;
    animation: pulse 1.5s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
  }

  /* Tabs */
  button[data-baseweb="tab"] {
    background: transparent !important;
    color: #9CA3AF !important;
    font-family: monospace !important;
    font-size: 12px !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #EF4444 !important;
    border-bottom: 2px solid #EF4444 !important;
  }

  /* Dataframe */
  .stDataFrame { background: #111827; }

  /* Button */
  .stButton > button {
    background: #EF4444 !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-family: monospace !important;
  }
  .stButton > button:hover {
    background: #DC2626 !important;
  }

  /* Plotly charts background */
  .js-plotly-plot { background: transparent !important; }

  /* Title */
  .main-title {
    font-size: 28px;
    font-weight: 800;
    color: #EF4444;
    font-family: 'Inter', sans-serif;
    letter-spacing: -0.02em;
  }
  .main-subtitle {
    font-size: 13px;
    color: #6B7280;
    margin-top: 2px;
    font-family: monospace;
  }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE ────────────────────────────────────────────────
if 'events' not in st.session_state:
    st.session_state.events = []
if 'total_count' not in st.session_state:
    st.session_state.total_count = 0
if 'critical_count' not in st.session_state:
    st.session_state.critical_count = 0
if 'violent_count' not in st.session_state:
    st.session_state.violent_count = 0
if 'risk_history' not in st.session_state:
    st.session_state.risk_history = []
if 'kafka_running' not in st.session_state:
    st.session_state.kafka_running = False


# ── KAFKA CONSUMER (background) ──────────────────────────────────
def try_consume_kafka(n_messages: int = 5) -> list:
    """
    Try to consume n_messages from Kafka.
    Returns empty list if Kafka not available.
    """
    try:
        from kafka import KafkaConsumer
        consumer = KafkaConsumer(
            'crime-events',
            bootstrap_servers='localhost:9092',
            auto_offset_reset='latest',
            consumer_timeout_ms=1000,
            value_deserializer=lambda x: json.loads(x.decode('utf-8'))
        )
        events = []
        for i, msg in enumerate(consumer):
            events.append(msg.value)
            if i >= n_messages - 1:
                break
        consumer.close()
        return events
    except Exception:
        return []


# ── LOAD DATA ────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_chicago_sample(n: int = 100_000):
    """Load a sample of Chicago data for EDA charts.
    FIX (see FIXES.md #9): now prefers the Gold-layer export
    (data/gold_export.csv, advanced-cleaned + feature-engineered by
    spark/hive_loader.py) over the raw CSV, via the same resolver
    every training script uses -- so the dashboard's charts and the
    models' training data come from the same source."""
    path = resolve_csv_path()
    try:
        df = pd.read_csv(path, nrows=n, dtype={'District': 'str'})
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df['hour']        = df['Date'].dt.hour
            df['day_of_week'] = df['Date'].dt.dayofweek
            df['month']       = df['Date'].dt.month
            df['year']        = df['Date'].dt.year
        return df
    except Exception as e:
        st.warning(f"Could not load CSV: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_full_stats():
    """Load full dataset stats (cached)."""
    path = resolve_csv_path()
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, usecols=['Primary Type', 'Year', 'Arrest'],
                         dtype={'Year': 'str'})
        return {
            'total':         len(df),
            'crime_types':   df['Primary Type'].nunique(),
            'year_range':    f"{df['Year'].min()} – {df['Year'].max()}",
            'arrest_rate':   f"{df['Arrest'].astype(str).str.upper().eq('TRUE').mean()*100:.1f}%"
        }
    except Exception:
        return {
            'total': '7,198,403',
            'crime_types': 35,
            'year_range': '2001–2025',
            'arrest_rate': '28.4%'
        }


# ── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
      <div style='font-size:32px;'>🔴</div>
      <div style='font-size:18px; font-weight:800; color:#EF4444;
                  font-family:monospace; letter-spacing:0.05em;'>
        CRIMESCOPE AI
      </div>
      <div style='font-size:10px; color:#6B7280; letter-spacing:0.1em;
                  font-family:monospace; margin-top:4px;'>
        REAL-TIME CRIME INTELLIGENCE
      </div>
    </div>
    """, unsafe_allow_html=True)

    # FIX (see FIXES.md #9): make it visible which data source is
    # actually powering the dashboard, instead of this being silent.
    _active_path = resolve_csv_path()
    _active_label = data_source_label(_active_path)
    if _active_label == "gold_layer_export":
        st.markdown(
            "<div style='text-align:center; font-size:11px; color:#10B981; "
            "font-family:monospace; padding:2px 0 10px;'>"
            "🟢 DATA SOURCE: Gold layer<br>(outlier-removed + feature-engineered)"
            "</div>", unsafe_allow_html=True)
    elif _active_label == "real_chicago_csv":
        st.markdown(
            "<div style='text-align:center; font-size:11px; color:#F59E0B; "
            "font-family:monospace; padding:2px 0 10px;'>"
            "🟡 DATA SOURCE: raw CSV<br>(run --with-hive to use Gold layer)"
            "</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            "<div style='text-align:center; font-size:11px; color:#6B7280; "
            "font-family:monospace; padding:2px 0 10px;'>"
            f"⚪ DATA SOURCE: {_active_label}"
            "</div>", unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    page = st.radio(
        "NAVIGATE",
        ["🔴 Live Dashboard",
         "🗺️ Crime Heatmap",
         "🤖 ML Prediction",
         "📊 Data Analysis",
         "⚙️ System Status"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Live Controls
    st.markdown(
        "<div class='section-header'>Live Controls</div>",
        unsafe_allow_html=True
    )

    mode = st.selectbox(
        "Data Source",
        ["🎭 Demo Mode (no Kafka needed)", "📡 Kafka Live Stream"],
        help="Demo Mode generates realistic synthetic events.\nKafka Mode reads from your running producer."
    )
    use_kafka = "Kafka" in mode

    speed = st.slider("Update Speed (sec)", 1, 10, 2)

    if st.button("▶ Start Live Feed"):
        st.session_state.kafka_running = True

    if st.button("⏹ Stop Feed"):
        st.session_state.kafka_running = False

    if st.button("🔄 Reset Counters"):
        st.session_state.events       = []
        st.session_state.total_count  = 0
        st.session_state.critical_count = 0
        st.session_state.violent_count  = 0
        st.session_state.risk_history   = []

    st.markdown("---")

    # System info
    st.markdown(
        "<div class='section-header'>System</div>",
        unsafe_allow_html=True
    )
    xgb_ok  = os.path.exists('ml/xgboost_crime.pkl')
    lgbm_ok = os.path.exists('ml/lightgbm_crime.pkl')
    cat_ok  = os.path.exists('ml/catboost_crime.pkl')
    lstm_ok = os.path.exists('ml/lstm_hotspot.h5')

    def _auc_badge(mkey):
        auc = get_model_metrics(mkey).get('roc_auc')
        return f"AUC {auc:.3f}" if auc is not None else "AUC —"

    st.markdown(f"""
    <div style='font-family:monospace; font-size:11px; line-height:2;'>
      {'✅' if xgb_ok  else '❌'} XGBoost &nbsp; ({_auc_badge('xgboost')})<br>
      {'✅' if lgbm_ok else '❌'} LightGBM &nbsp; ({_auc_badge('lightgbm')})<br>
      {'✅' if cat_ok  else '❌'} CatBoost &nbsp; ({_auc_badge('catboost')})<br>
      {'✅' if lstm_ok else '❌'} LSTM Model<br>
      {'🟢' if st.session_state.kafka_running else '🔴'} Live Feed<br>
      📦 Events: {st.session_state.total_count:,}
    </div>
    """, unsafe_allow_html=True)

    if not (xgb_ok and lgbm_ok and cat_ok):
        st.warning(
            "Train missing models: `python ml/train_xgboost.py`, "
            "`python ml/train_lightgbm.py`, `python ml/train_catboost.py`"
        )
    if not lstm_ok:
        st.warning("Run: python ml/train_lstm.py")


# ════════════════════════════════════════════════════════════════
# PAGE 1: LIVE DASHBOARD
# ════════════════════════════════════════════════════════════════
if "Live Dashboard" in page:

    # Header
    col_title, col_badge = st.columns([4, 1])
    with col_title:
        st.markdown("""
        <div class='main-title'>🔴 CrimeScope AI</div>
        <div class='main-subtitle'>
          Real-Time Urban Crime Intelligence &amp; Predictive Policing Platform
        </div>
        """, unsafe_allow_html=True)
    with col_badge:
        st.markdown(
            f"<div style='padding-top:16px;'>"
            f"<span class='live-badge'>{'● LIVE' if st.session_state.kafka_running else '○ PAUSED'}</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.markdown("---")

    # ── STAT METRICS ────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Events", f"{st.session_state.total_count:,}")
    with m2:
        st.metric(
            "🔴 Critical Alerts",
            f"{st.session_state.critical_count:,}",
            delta=f"{st.session_state.critical_count} alerts"
            if st.session_state.critical_count > 0 else None,
            delta_color="inverse"
        )
    with m3:
        st.metric("⚠️ Violent Crimes", f"{st.session_state.violent_count:,}")
    with m4:
        avg_risk = (
            np.mean([e['risk_score'] for e in st.session_state.events[-50:]])
            if st.session_state.events else 0
        )
        st.metric("Avg Risk Score (XGBoost)", f"{avg_risk:.2f}")

    # ── CRITICAL ALERT BANNER ────────────────────────────────────
    recent_critical = [
        e for e in st.session_state.events[-10:]
        if e.get('risk_level') == 'CRITICAL'
    ]
    if recent_critical:
        last = recent_critical[-1]
        st.markdown(
            f"<div class='alert-banner'>"
            f"🚨 CRITICAL ALERT — {last.get('crime_type','UNKNOWN')} "
            f"at ({last.get('latitude',0):.4f}, {last.get('longitude',0):.4f}) "
            f"| Risk: {last.get('risk_score',0):.2f} "
            f"| District: {last.get('district','?')}"
            f"</div>",
            unsafe_allow_html=True
        )

    # ── MAIN AREA: RISK CHART + EVENT FEED ──────────────────────
    col_chart, col_feed = st.columns([2, 1])

    with col_chart:
        st.markdown(
            "<div class='section-header'>Live Risk Score — XGBoost</div>",
            unsafe_allow_html=True
        )
        if st.session_state.risk_history:
            chart_df = pd.DataFrame(st.session_state.risk_history[-60:])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=chart_df['time'],
                y=chart_df['risk'],
                mode='lines',
                line=dict(color='#EF4444', width=2),
                fill='tozeroy',
                fillcolor='rgba(239,68,68,0.1)',
                name='Risk Score'
            ))
            fig.add_hline(
                y=0.75, line_dash="dash",
                line_color="#EF4444", opacity=0.5,
                annotation_text="CRITICAL threshold"
            )
            fig.add_hline(
                y=0.5, line_dash="dash",
                line_color="#F97316", opacity=0.5,
                annotation_text="HIGH threshold"
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#9CA3AF',
                height=240,
                margin=dict(l=0, r=0, t=10, b=30),
                xaxis=dict(
                    title="Event Time",
                    showgrid=False,
                    showticklabels=False
                ),
                yaxis=dict(
                    title="XGBoost Risk Score (0-1)",
                    showgrid=True,
                    gridcolor='#1F2937',
                    range=[0, 1]
                ),
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Start the live feed to see risk scores")

        # Crime type distribution (last 100 events)
        if len(st.session_state.events) >= 5:
            st.markdown(
                "<div class='section-header'>Crime Type Distribution (last 100 events)</div>",
                unsafe_allow_html=True
            )
            recent = st.session_state.events[-100:]
            types  = pd.Series([e['crime_type'] for e in recent]).value_counts().head(8)
            fig2   = go.Figure(go.Bar(
                x=types.values,
                y=types.index,
                orientation='h',
                marker_color='#EF4444',
                marker_opacity=0.8
            ))
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#9CA3AF',
                height=240,
                margin=dict(l=0, r=0, t=10, b=30),
                xaxis=dict(title="Event Count", showgrid=True, gridcolor='#1F2937'),
                yaxis=dict(title="Crime Type", showgrid=False)
            )
            st.plotly_chart(fig2, use_container_width=True)

    with col_feed:
        st.markdown(
            "<div class='section-header'>Live Event Feed</div>",
            unsafe_allow_html=True
        )
        if st.session_state.events:
            for ev in reversed(st.session_state.events[-20:]):
                rl    = ev.get('risk_level', 'MODERATE')
                css   = f"event-{rl.lower()}"
                emoji = "🔴" if rl == "CRITICAL" else "🟠" if rl == "HIGH" else "🟡"
                ts    = ev.get('timestamp', '')[:19].replace('T', ' ')
                st.markdown(
                    f"<div class='{css}'>"
                    f"{emoji} <b>{ev.get('crime_type','?')}</b><br>"
                    f"<span style='color:#9CA3AF'>"
                    f"D{ev.get('district','?')} · "
                    f"Risk: {ev.get('risk_score',0):.2f} · "
                    f"{ts[-8:]}"
                    f"</span></div>",
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                "<div style='color:#6B7280; font-family:monospace; "
                "font-size:12px; padding:20px; text-align:center;'>"
                "Start the live feed<br>to see events here</div>",
                unsafe_allow_html=True
            )

    # ── AUTO-REFRESH LOOP ────────────────────────────────────────
    if st.session_state.kafka_running:
        # Try Kafka first, fall back to demo
        if use_kafka:
            new_events = try_consume_kafka(5)
        else:
            new_events = []

        if not new_events:
            # Demo mode — generate synthetic events
            new_events = generate_demo_events(random.randint(1, 4))

        for ev in new_events:
            # Score the event
            result = predict_event(
                lat=ev.get('latitude', 41.8781),
                lon=ev.get('longitude', -87.6298),
                hour=ev.get('hour', datetime.datetime.now().hour),
                day_of_week=ev.get('day_of_week', datetime.datetime.now().weekday()),
                month=ev.get('month', datetime.datetime.now().month),
                district=float(str(ev.get('district', '1')).replace('?', '1') or 1)
            )
            ev.update(result)

            st.session_state.events.append(ev)
            st.session_state.total_count    += 1
            st.session_state.violent_count  += int(ev.get('is_violent', False))
            if ev.get('risk_level') == 'CRITICAL':
                st.session_state.critical_count += 1

            # Risk history for chart
            st.session_state.risk_history.append({
                'time': datetime.datetime.now().strftime('%H:%M:%S'),
                'risk': ev.get('risk_score', 0)
            })

        # Keep last 200 events only
        if len(st.session_state.events) > 200:
            st.session_state.events = st.session_state.events[-200:]
        if len(st.session_state.risk_history) > 200:
            st.session_state.risk_history = st.session_state.risk_history[-200:]

        time.sleep(speed)
        st.rerun()


# ════════════════════════════════════════════════════════════════
# PAGE 2: CRIME HEATMAP
# ════════════════════════════════════════════════════════════════
elif "Heatmap" in page:
    st.markdown(
        "<div class='main-title'>🗺️ Live Crime Heatmap</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    col_ctrl, col_info = st.columns([2, 1])
    with col_ctrl:
        regen = st.button("🔄 Regenerate Map")

    with col_info:
        if st.session_state.events:
            st.metric("Events on map", len(st.session_state.events))
        st.metric("Data source", "Chicago PD CLEAR (7M records)")

    # Generate and display map
    if regen or not os.path.exists('dashboard/heatmap.html'):
        with st.spinner("Generating heatmap from 60,000 recent incidents..."):
            generate_chicago_heatmap(
                st.session_state.events if st.session_state.events else None
            )

    if os.path.exists('dashboard/heatmap.html'):
        with open('dashboard/heatmap.html', 'r') as f:
            html = f.read()
        st.components.v1.html(html, height=580, scrolling=False)
    else:
        st.error("Heatmap not found — click Regenerate Map")

    # Legend
    st.markdown("---")
    l1, l2, l3, l4 = st.columns(4)
    with l1:
        st.markdown(
            "🔴 **CRITICAL** — Risk > 75%",
            unsafe_allow_html=True
        )
    with l2:
        st.markdown(
            "🟠 **HIGH** — Risk 50–75%",
            unsafe_allow_html=True
        )
    with l3:
        st.markdown(
            "🟡 **MODERATE** — Risk < 50%",
            unsafe_allow_html=True
        )
    with l4:
        st.markdown(
            "🔵 **Low** — Minimal risk",
            unsafe_allow_html=True
        )


# ════════════════════════════════════════════════════════════════
# PAGE 3: ML PREDICTION
# ════════════════════════════════════════════════════════════════
elif "Prediction" in page:
    st.markdown(
        "<div class='main-title'>🤖 ML Crime Prediction</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(
        ["🎯 Single Event Predictor", "📈 LSTM Hotspot Forecast", "🔍 SHAP Explainability"]
    )

    # ── TAB 1: Multi-Model Predictor (XGBoost / LightGBM / CatBoost) ─
    with tab1:
        st.markdown("#### Enter crime event parameters to predict violence risk")

        _available = get_available_models()
        _model_labels = {
            'xgboost': '🔴 XGBoost', 'lightgbm': '🟢 LightGBM', 'catboost': '🟠 CatBoost'
        }
        _model_choice_options = ['compare_all'] + _available if _available else ['xgboost']
        model_choice = st.radio(
            "Model",
            _model_choice_options,
            format_func=lambda k: "🔬 Compare All 3 Models" if k == 'compare_all'
                else _model_labels.get(k, k),
            horizontal=True
        )
        if not _available:
            st.warning(
                "No trained models found yet. Run `python ml/train_xgboost.py`, "
                "`python ml/train_lightgbm.py`, and `python ml/train_catboost.py` "
                "to enable real predictions (using a deterministic heuristic "
                "fallback until then)."
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            lat = st.number_input(
                "Latitude", value=41.8781, min_value=41.6, max_value=42.1, format="%.4f",
                help="Chicago latitude range: 41.6 – 42.1"
            )
            hour = st.slider("Hour of Day", 0, 23, 22)
            location_desc = st.selectbox(
                "Location Type",
                COMMON_LOCATION_TYPES,
                index=0,
                help="Where the event takes place — a strong real-world "
                     "predictor of violent vs. non-violent crime"
            )
        with c2:
            lon = st.number_input(
                "Longitude", value=-87.6298, min_value=-87.95, max_value=-87.3, format="%.4f",
                help="Chicago longitude range: -87.95 – -87.3"
            )
            day_of_week = st.selectbox(
                "Day of Week",
                [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"),
                 (3, "Thursday"), (4, "Friday"), (5, "Saturday"), (6, "Sunday")],
                format_func=lambda x: x[1]
            )
        with c3:
            district = st.selectbox(
                "Police District",
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 22, 24, 25],
                index=6
            )
            month = st.slider("Month", 1, 12, 7)

        if st.button("🔮 Predict Risk", use_container_width=True):
            _dow = day_of_week[0] if isinstance(day_of_week, tuple) else day_of_week

            if model_choice == 'compare_all':
                all_results = predict_event_all_models(
                    lat=lat, lon=lon, hour=hour, day_of_week=_dow,
                    month=month, district=float(district),
                    location_desc=location_desc
                )
                st.markdown("---")
                st.markdown("**🔬 Model Comparison**")

                cmp_cols = st.columns(len(all_results))
                for col, (mkey, res) in zip(cmp_cols, all_results.items()):
                    with col:
                        color = res['risk_color']
                        st.markdown(
                            f"<div style='text-align:center; padding:16px; "
                            f"background:rgba(0,0,0,0.3); border-radius:12px; "
                            f"border:2px solid {color};'>"
                            f"<div style='font-size:12px; color:#9CA3AF; "
                            f"text-transform:uppercase; letter-spacing:0.08em;'>"
                            f"{_model_labels.get(mkey, mkey)}</div>"
                            f"<div style='font-size:32px; font-weight:800; color:{color};'>"
                            f"{res['risk_pct']}</div>"
                            f"<div style='font-size:13px; color:{color}; font-weight:600; "
                            f"font-family:monospace;'>{res['risk_level']}</div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )

                # Bar chart comparing risk scores across models, with axis titles
                cmp_df = pd.DataFrame([
                    {"Model": _model_labels.get(k, k).split(" ")[-1], "Risk Score": v['risk_score']}
                    for k, v in all_results.items()
                ])
                fig_cmp = go.Figure(go.Bar(
                    x=cmp_df['Model'], y=cmp_df['Risk Score'],
                    marker_color=['#EF4444', '#22C55E', '#F59E0B'][:len(cmp_df)],
                    text=cmp_df['Risk Score'].round(3), textposition='outside'
                ))
                fig_cmp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#9CA3AF', height=280,
                    margin=dict(l=0, r=0, t=20, b=0),
                    xaxis=dict(title="Model", showgrid=False),
                    yaxis=dict(title="Predicted Risk Score (0-1)", range=[0, 1],
                               showgrid=True, gridcolor='#1F2937'),
                    showlegend=False
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

                # Metrics table for all 3 models
                st.markdown("**📊 Model Performance (measured at training time)**")
                metrics_rows = []
                for mkey in ['xgboost', 'lightgbm', 'catboost']:
                    m = get_model_metrics(mkey)
                    metrics_rows.append({
                        "Model": _model_labels.get(mkey, mkey),
                        "ROC-AUC": _fmt_metric(m.get('roc_auc')),
                        "Accuracy": _fmt_metric(m.get('accuracy'), suffix='%', ndigits=2),
                        "Trained on": f"{m.get('n_train'):,} events" if isinstance(m.get('n_train'), int) else "—",
                        "Data source": m.get('data_source', '—'),
                    })
                st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

            else:
                result = predict_event(
                    lat=lat, lon=lon, hour=hour, day_of_week=_dow,
                    month=month, district=float(district),
                    location_desc=location_desc, model_name=model_choice
                )

                st.markdown("---")
                r1, r2, r3 = st.columns(3)
                with r1:
                    color = result['risk_color']
                    st.markdown(
                        f"<div style='text-align:center; padding:20px; "
                        f"background:rgba(0,0,0,0.3); border-radius:12px; "
                        f"border:2px solid {color};'>"
                        f"<div style='font-size:48px; font-weight:800; color:{color};'>"
                        f"{result['risk_pct']}</div>"
                        f"<div style='font-size:16px; color:{color}; font-weight:600; "
                        f"font-family:monospace; letter-spacing:0.1em;'>"
                        f"{result['risk_level']}</div>"
                        f"<div style='font-size:11px; color:#6B7280; margin-top:6px;'>"
                        f"Violence Probability</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                with r2:
                    st.markdown("**📍 Input Parameters**")
                    st.markdown(f"""
                    - **Location:** ({lat:.4f}, {lon:.4f})
                    - **Location type:** {location_desc}
                    - **Hour:** {hour}:00 {"🌙 Night" if result['is_night'] else "☀️ Day"}
                    - **Day:** {"Weekend 📅" if result['is_weekend'] else "Weekday"}
                    - **District:** {district}
                    - **Month:** {month}
                    """)
                with r3:
                    st.markdown("**🧠 Model Explanation**")
                    st.info(result['explanation'])
                    _m = get_model_metrics(model_choice)
                    _n_train = _m.get('n_train')
                    _n_train_str = f"{_n_train:,} events (source: {_m.get('data_source', 'unknown')})" \
                        if isinstance(_n_train, int) else "— (run `python ml/train_xgboost.py`)"
                    st.markdown(f"""
                    - **Model:** {_m.get('model_type', model_choice)}
                    - **Trained on:** {_n_train_str}
                    - **ROC-AUC:** {_fmt_metric(_m.get('roc_auc'))}
                    - **Accuracy:** {_fmt_metric(_m.get('accuracy'), suffix='%', ndigits=2)}
                    - **Score source:** `{result.get('risk_source', model_choice)}`
                    """)

    # ── TAB 2: LSTM Forecast ──────────────────────────────────────
    with tab2:
        st.markdown("#### LSTM Temporal Hotspot Predictor")
        st.markdown(
            "Enter the last 14 days of daily crime counts for a district "
            "to predict tomorrow's risk level."
        )

        col_d, col_s = st.columns([1, 2])
        with col_d:
            selected_district = st.selectbox(
                "Select District", [1, 2, 3, 5, 7, 8, 11, 14, 25], index=5
            )

            # FIX (see FIXES.md #6): these 14 fields used to default to
            # random.randint(20, 80) on EVERY Streamlit rerun (which
            # happens on every widget interaction, not just page load),
            # so the "historical data" shown was fake and reshuffled
            # itself while the user was still typing. It also didn't
            # vary by district, undermining the district picker further.
            # Fix: seed a plausible, DETERMINISTIC starting sequence
            # once per district (so switching districts gives a
            # different, repeatable baseline) and store it in
            # session_state so it no longer changes on every rerun.
            # This is still sample/placeholder data, not a live feed of
            # real Silver/Gold daily counts (the dashboard doesn't
            # query Hive -- see the "known limitations" section in
            # FIXES.md) -- so it's clearly labeled as such below.
            seq_state_key = f"day_seq_{selected_district}"
            if seq_state_key not in st.session_state:
                district_seed = np.random.default_rng(int(selected_district))
                base = 30 + (int(selected_district) % 9) * 5  # spread baselines by district
                st.session_state[seq_state_key] = [
                    int(max(0, base + district_seed.normal(0, 8)))
                    for _ in range(14)
                ]

            st.caption("Sample/editable baseline — replace with this district's "
                       "real recent daily counts before relying on the forecast.")
            st.markdown("**14-day crime counts:**")
            days_input = []
            for i in range(14):
                val = st.number_input(
                    f"Day {i+1}",
                    min_value=0, max_value=200,
                    value=st.session_state[seq_state_key][i],
                    key=f"day_{selected_district}_{i}"
                )
                days_input.append(val)

            predict_btn = st.button("📈 Forecast Tomorrow", use_container_width=True)

        with col_s:
            # Show the sequence chart
            fig_seq = go.Figure()
            fig_seq.add_trace(go.Scatter(
                x=list(range(1, 15)),
                y=days_input,
                mode='lines+markers',
                line=dict(color='#3B82F6', width=2),
                marker=dict(size=8),
                name='Historical'
            ))
            if predict_btn:
                from ml.predict import predict_next_day
                # FIX (see FIXES.md #5): selected_district used to be
                # collected but never actually passed to the predictor,
                # so every district silently got District 8's model
                # scale. Now it's passed through.
                lstm_result = predict_next_day(days_input, district=selected_district)
                # Add prediction point
                fig_seq.add_trace(go.Scatter(
                    x=[15],
                    y=[lstm_result['predicted_count']],
                    mode='markers',
                    marker=dict(
                        color='#EF4444', size=14,
                        symbol='star'
                    ),
                    name=f"Prediction: Day 15"
                ))
                # Show result
                trend_color = {
                    'rising': '#EF4444',
                    'falling': '#22C55E',
                    'stable': '#EAB308'
                }.get(lstm_result['trend'], '#9CA3AF')
                trend_emoji = {
                    'rising': '📈', 'falling': '📉', 'stable': '➡️'
                }.get(lstm_result['trend'], '➡️')

                st.markdown("---")
                st.markdown(
                    f"<div style='background:rgba(0,0,0,0.3); border-radius:12px; "
                    f"padding:20px; border:1px solid {trend_color}; "
                    f"text-align:center;'>"
                    f"<div style='font-size:42px; font-weight:800; color:{trend_color};'>"
                    f"{lstm_result['predicted_count']}</div>"
                    f"<div style='color:{trend_color}; font-family:monospace; "
                    f"font-size:14px; font-weight:600;'>"
                    f"{trend_emoji} {lstm_result['trend'].upper()} TREND</div>"
                    f"<div style='color:#9CA3AF; font-size:11px; margin-top:6px;'>"
                    f"Predicted crimes tomorrow · District {selected_district}</div>"
                    f"<div style='color:#6B7280; font-size:10px; margin-top:4px;'>"
                    f"{lstm_result['confidence']}</div>"
                    f"</div>",
                    unsafe_allow_html=True
                )

            fig_seq.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#9CA3AF',
                height=280,
                margin=dict(l=0, r=0, t=30, b=0),
                xaxis=dict(
                    title='Day',
                    showgrid=True,
                    gridcolor='#1F2937'
                ),
                yaxis=dict(
                    title='Daily Crime Count',
                    showgrid=True,
                    gridcolor='#1F2937'
                ),
                title=dict(
                    text=f'District {selected_district} — 14-Day Sequence',
                    font_color='#E5E7EB'
                )
            )
            st.plotly_chart(fig_seq, use_container_width=True)

    # ── TAB 3: SHAP ───────────────────────────────────────────────
    with tab3:
        st.markdown("#### SHAP Feature Importance — Why the model predicts CRITICAL")
        st.markdown(
            "SHAP (SHapley Additive exPlanations) shows which features "
            "push the risk score up or down for each prediction. "
            "This is what makes CrimeScope explainable — not a black box."
        )

        if os.path.exists('plots/shap_importance.png'):
            st.image('plots/shap_importance.png',
                     caption='SHAP Summary Plot — Feature contributions to violence prediction',
                     use_column_width=True)
        else:
            st.warning(
                "SHAP plot not generated yet. "
                "Run: python ml/train_xgboost.py"
            )

        if os.path.exists('plots/feature_importance.png'):
            st.image('plots/feature_importance.png',
                     caption='XGBoost Feature Importance',
                     use_column_width=True)

        st.markdown("---")
        st.markdown("**What each feature means:**")
        feature_df = pd.DataFrame({
            'Feature':     ['is_night', 'Latitude', 'Longitude', 'hour',
                           'district_num', 'day_of_week', 'month', 'is_weekend'],
            'Meaning':     ['Crime after 8PM or before 6AM',
                           'Geographic latitude of incident',
                           'Geographic longitude of incident',
                           'Hour of the day (0–23)',
                           'Police district number',
                           'Day of week (0=Mon, 6=Sun)',
                           'Month of year (1–12)',
                           'Saturday or Sunday'],
            'Impact':      ['⬆️ High — Night hours most dangerous',
                           '⬆️ High — Location is key predictor',
                           '⬆️ High — Location is key predictor',
                           '⬆️ Medium — Midnight peak',
                           '⬆️ Medium — Some districts higher risk',
                           '⬆️ Low — Weekends slightly higher',
                           '↕️ Low — Summer slightly higher',
                           '⬆️ Low — Weekends slightly higher']
        })
        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True
        )


# ════════════════════════════════════════════════════════════════
# PAGE 4: DATA ANALYSIS
# ════════════════════════════════════════════════════════════════
elif "Analysis" in page:
    st.markdown(
        "<div class='main-title'>📊 Chicago Crime Data Analysis</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    stats = load_full_stats()
    s1, s2, s3, s4 = st.columns(4)
    with s1: st.metric("Total Records",   f"{stats.get('total',0):,}" if isinstance(stats.get('total'), int) else stats.get('total','—'))
    with s2: st.metric("Crime Types",     stats.get('crime_types', '—'))
    with s3: st.metric("Year Range",      stats.get('year_range', '—'))
    with s4: st.metric("Arrest Rate",     stats.get('arrest_rate', '—'))

    st.markdown("---")

    with st.spinner("Loading charts..."):
        df = load_chicago_sample(100_000)

    if df.empty:
        st.error(
            "Dataset not found at data/Crimes_-_2001_to_Present.csv\n"
            "Make sure you copied the CSV into the data/ folder."
        )
    else:
        tab_a, tab_b, tab_c, tab_d = st.tabs(
            ["⏰ Time Patterns", "🗂️ Crime Types", "📅 Trends", "🏘️ Districts"]
        )

        # ── Time Patterns ────────────────────────────────────────
        with tab_a:
            c1, c2 = st.columns(2)
            with c1:
                if os.path.exists('plots/crime_by_hour.png'):
                    st.image('plots/crime_by_hour.png', use_column_width=True)
                elif 'hour' in df.columns:
                    hourly = df.groupby('hour').size().reset_index(name='count')
                    fig = px.bar(
                        hourly, x='hour', y='count',
                        color_discrete_sequence=['#EF4444'],
                        title='Crimes by Hour of Day'
                    )
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#9CA3AF'
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with c2:
                if os.path.exists('plots/crime_by_day.png'):
                    st.image('plots/crime_by_day.png', use_column_width=True)
                elif 'day_of_week' in df.columns:
                    days   = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                    daily  = df.groupby('day_of_week').size()
                    colors = ['#EF4444' if i >= 5 else '#F97316' for i in range(7)]
                    fig = go.Figure(go.Bar(
                        x=days, y=daily.values,
                        marker_color=colors, opacity=0.85
                    ))
                    fig.update_layout(
                        title='Crimes by Day of Week',
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#9CA3AF'
                    )
                    st.plotly_chart(fig, use_container_width=True)

            if os.path.exists('plots/violent_by_hour.png'):
                st.image('plots/violent_by_hour.png', use_column_width=True)

        # ── Crime Types ───────────────────────────────────────────
        with tab_b:
            c1, c2 = st.columns(2)
            with c1:
                if os.path.exists('plots/crime_types.png'):
                    st.image('plots/crime_types.png', use_column_width=True)
                elif 'Primary Type' in df.columns:
                    tc  = df['Primary Type'].value_counts().head(12).reset_index()
                    tc.columns = ['crime_type', 'count']
                    fig = px.bar(
                        tc, x='count', y='crime_type',
                        orientation='h',
                        color_discrete_sequence=['#EF4444'],
                        title='Top 12 Crime Types'
                    )
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#9CA3AF'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            with c2:
                if os.path.exists('plots/violent_ratio.png'):
                    st.image('plots/violent_ratio.png', use_column_width=True)

        # ── Trends ───────────────────────────────────────────────
        with tab_c:
            if os.path.exists('plots/crime_by_year.png'):
                st.image('plots/crime_by_year.png', use_column_width=True)
            elif 'year' in df.columns:
                yearly = df.groupby('year').size().reset_index(name='count')
                fig = px.line(
                    yearly, x='year', y='count',
                    color_discrete_sequence=['#EF4444'],
                    title='Chicago Crime Count by Year'
                )
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#9CA3AF'
                )
                st.plotly_chart(fig, use_container_width=True)

            if os.path.exists('plots/lstm_prediction.png'):
                st.image(
                    'plots/lstm_prediction.png',
                    caption='LSTM: Predicted vs Actual Crime Count (District 8)',
                    use_column_width=True
                )

        # ── Districts ─────────────────────────────────────────────
        with tab_d:
            if 'District' in df.columns:
                dist = df.groupby('District').size().sort_values(ascending=False).head(15)
                dist_df = dist.reset_index()
                dist_df.columns = ['District', 'Crimes']
                fig = px.bar(
                    dist_df, x='District', y='Crimes',
                    color='Crimes',
                    color_continuous_scale='Reds',
                    title='Crime Count by Police District (Top 15)'
                )
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#9CA3AF'
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")
                st.markdown("**Raw district data:**")
                st.dataframe(dist_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════
# PAGE 5: SYSTEM STATUS
# ════════════════════════════════════════════════════════════════
elif "System" in page:
    st.markdown(
        "<div class='main-title'>⚙️ System Status</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    st.markdown("#### Pipeline Architecture (Medallion: Bronze → Silver → Gold)")
    _xgb_auc = _fmt_metric(get_model_metrics('xgboost').get('roc_auc'))
    _lgb_auc = _fmt_metric(get_model_metrics('lightgbm').get('roc_auc'))
    _cat_auc = _fmt_metric(get_model_metrics('catboost').get('roc_auc'))
    st.code(f"""
    Chicago CSV (7M records) — Kaggle: utkarshx27/crimes-2001-to-present
          │
          ▼  [Kafka Producer]  python kafka/producer_crimes.py
    Topic: crime-events  (3 partitions)
          │
          ▼  [Spark Streaming]  spark-submit spark/stream_processor.py
    ┌─────────────────────────────────────────────────────────┐
    │  BRONZE  crimescope_bronze.crime_events_raw               │
    │          Raw Kafka payload, minimal casting, append-only  │
    ├─────────────────────────────────────────────────────────┤
    │  SILVER  crimescope_silver.crime_events_clean             │
    │          Deduped, validated, feature-engineered           │
    │          (time cyclical enc. + geo lookup + loc-type risk)│
    ├─────────────────────────────────────────────────────────┤
    │  GOLD    crimescope_gold.crime_risk_scores                 │
    │          Scored by XGBoost / LightGBM / CatBoost           │
    │  GOLD    crimescope_gold.hotspot_predictions                │
    │          LSTM 14-day forecasts, serving-ready               │
    └─────────────────────────────────────────────────────────┘
          │
          ▼  [HDFS + Hive]  docker exec hive hive -f hive/create_tables.sql
    /crimescope/bronze/ · /crimescope/silver/ · /crimescope/gold/
          │
          ▼  [ML Models]  (all 3 share ml/feature_engineering.py)
    XGBoost  → {_xgb_auc} ROC-AUC   (python ml/train_xgboost.py)
    LightGBM → {_lgb_auc} ROC-AUC   (python ml/train_lightgbm.py)
    CatBoost → {_cat_auc} ROC-AUC   (python ml/train_catboost.py)
    LSTM     → Temporal hotspot (14-day sequences)
          │
          ▼  [Streamlit Dashboard]  streamlit run dashboard/app.py
    Live feed (Gold) · Heatmap · Prediction (pick a model or compare all 3)
    """, language="text")

    st.markdown("---")
    st.markdown("#### File Status")

    files_to_check = [
        ("data/Crimes_-_2001_to_Present.csv", "Chicago CSV (real Kaggle export or synthetic)"),
        ("ml/feature_encoders.pkl",           "Shared feature encoders (hotspot/geo/location-type)"),
        ("ml/xgboost_crime.pkl",              "XGBoost model"),
        ("ml/lightgbm_crime.pkl",             "LightGBM model"),
        ("ml/catboost_crime.pkl",             "CatBoost model"),
        ("ml/feature_names.pkl",              "Feature schema"),
        ("ml/model_metrics.json",             "All 3 models' training metrics (ROC-AUC)"),
        ("ml/lstm_hotspot.h5",                "LSTM model"),
        ("ml/lstm_scaler.pkl",                "LSTM scaler"),
        ("plots/shap_importance_xgboost.png",  "SHAP chart (XGBoost)"),
        ("dashboard/heatmap.html",             "Chicago heatmap"),
        ("hive/create_tables.sql",             "Bronze/Silver/Gold Hive DDL"),
    ]

    status_df = pd.DataFrame([{
        'File':   desc,
        'Path':   path,
        'Status': '✅ Found' if os.path.exists(path) else '❌ Missing'
    } for path, desc in files_to_check])

    st.dataframe(status_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Docker Services")
    st.code("""
    # Check all containers:
    docker ps

    # Expected (8 containers):
    zk                       confluentinc/cp-zookeeper:7.4.0           Up
    kafka                    confluentinc/cp-kafka:7.4.0               Up
    namenode                 bde2020/hadoop-namenode:...                Up
    datanode                 bde2020/hadoop-datanode:...                Up
    hive                     bde2020/hive:2.3.2-postgresql-metastore   Up
    hive-metastore-postgresql bde2020/hive-metastore-postgresql:2.3.0  Up
    spark                    bitnamilegacy/spark:3.4                    Up
    spark-worker             bitnamilegacy/spark:3.4                    Up
    """, language="bash")

    st.markdown("#### Run Order")
    st.code("""
    # Step 1: Start Docker
    docker compose up -d

    # Step 2: Explore data
    python explore.py

    # Step 3: Train models (do once)
    python ml/train_xgboost.py     # ~5-8 min
    python ml/train_lstm.py        # ~8-12 min

    # Step 4: Generate maps
    python ml/generate_maps.py

    # Step 5: Load Hive tables (optional)
    spark-submit spark/hive_loader.py

    # Step 6: Start Kafka producer (Terminal 1)
    python kafka/producer_crimes.py

    # Step 7: Start Spark Streaming (Terminal 2)
    spark-submit \\
      --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1 \\
      --master local[4] \\
      spark/stream_processor.py

    # Step 8: Run dashboard (Terminal 3)
    streamlit run dashboard/app.py
    """, language="bash")

    st.markdown("#### Verify URLs")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Streamlit Dashboard**
        http://localhost:8501
        """)
    with col2:
        st.markdown("""
        **Hadoop NameNode UI**
        http://localhost:9870
        """)
    with col3:
        st.markdown("""
        **Spark Master UI**
        http://localhost:8080
        """)
