#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  CRIMESCOPE AI — Demo Startup Script (headless-VM safe)
#  Usage: chmod +x start_demo.sh && ./start_demo.sh [--with-hive]
#  NOTE: don't run this with sudo — see setup note at the bottom
#        of the chat message for the one-time docker-group fix.
#
#  FIX (see FIXES.md #3): this script used to NEVER run the batch/
#  Hive side of the Lambda architecture at all (hive/create_tables.sql,
#  hive/upload_to_hdfs.sh, spark/hive_loader.py) -- only the streaming
#  path. That meant the medallion Bronze/Silver/Gold pipeline could
#  silently go untested unless someone knew to run those three steps
#  by hand. Pass --with-hive to also run the batch path.
# ═══════════════════════════════════════════════════════════════
set -uo pipefail

WITH_HIVE=false
for arg in "$@"; do
    if [ "$arg" = "--with-hive" ]; then
        WITH_HIVE=true
    fi
done

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

echo ""
echo -e "${RED}╔═══════════════════════════════════════════╗${NC}"
echo -e "${RED}║       CRIMESCOPE AI — Starting Up         ║${NC}"
echo -e "${RED}╚═══════════════════════════════════════════╝${NC}"
echo ""

# ── Step 0: Python venv ─────────────────────────────────────────
echo -e "${BLUE}[0/6] Checking Python environment...${NC}"
if [ ! -d "venv" ]; then
    echo "      venv not found — creating it..."
    python3 -m venv venv
fi
source venv/bin/activate

# Install deps only if streamlit isn't already there (avoids re-running pip every launch)
if ! python -c "import streamlit" &>/dev/null; then
    echo "      Installing requirements.txt (first run, this can take a few minutes)..."
    pip install --upgrade pip -q
    pip install -r requirements.txt -q
fi
echo -e "${GREEN}      ✅ venv ready ($(python --version))${NC}"

# ── Step 1: Start Docker ────────────────────────────────────────
echo ""
echo -e "${BLUE}[1/6] Starting Docker services...${NC}"
docker compose up -d
echo "      Waiting 60 seconds for services to initialize..."
sleep 60

RUNNING=$(docker ps --format "{{.Names}}" | wc -l)
echo -e "${GREEN}      ✅ $RUNNING containers running${NC}"
if [ "$RUNNING" -lt 7 ]; then
    echo -e "${YELLOW}      ⚠️  Expected 7 containers — run 'docker compose ps' to see what failed${NC}"
fi

# ── Step 2: Check models ────────────────────────────────────────
echo ""
echo -e "${BLUE}[2/6] Checking ML models...${NC}"

if [ -f "ml/xgboost_crime.pkl" ]; then
    echo -e "${GREEN}      ✅ XGBoost model found${NC}"
else
    echo -e "${YELLOW}      ⚠️  XGBoost model missing — training now...${NC}"
    python ml/train_xgboost.py
fi

if [ -f "ml/lstm_hotspot.h5" ]; then
    echo -e "${GREEN}      ✅ LSTM model found${NC}"
else
    echo -e "${YELLOW}      ⚠️  LSTM model missing — training now...${NC}"
    python ml/train_lstm.py
fi

# ── Step 3: Generate map ────────────────────────────────────────
echo ""
echo -e "${BLUE}[3/6] Generating crime heatmap...${NC}"
python ml/generate_maps.py
echo -e "${GREEN}      ✅ Map generated${NC}"

# ── Step 3.5 (optional): Batch/Hive medallion pipeline ───────────
if [ "$WITH_HIVE" = true ]; then
    echo ""
    echo -e "${BLUE}[3.5] Loading batch/Hive medallion pipeline (--with-hive)...${NC}"
    echo "      Creating Bronze/Silver/Gold Hive databases..."
    docker exec hive hive -f /crimescope/hive/create_tables.sql
    echo "      Uploading raw CSV to HDFS (was previously a missing, undocumented step)..."
    bash hive/upload_to_hdfs.sh
    echo "      Running batch loader (Bronze[raw] -> Silver[basic clean] -> Gold[outlier removal + feature engineering] -> Gold[scored])..."
    docker exec spark spark-submit /crimescope/spark/hive_loader.py
    echo "      Verifying Hive tables..."
    docker exec spark spark-submit /crimescope/spark/verify_hive.py
    echo "      Pulling Gold export (data/gold_export.csv) out of the Spark container..."
    echo "      (hive_loader.py already writes it there -- see FIXES.md #9; this just"
    echo "       copies it to the host so local pandas/sklearn training, which runs"
    echo "       OUTSIDE the container, can see it)"
    docker cp spark:/crimescope/data/gold_export.csv data/gold_export.csv
    echo -e "${GREEN}      ✅ Batch/Hive pipeline loaded — ML training will now prefer data/gold_export.csv${NC}"
fi

# ── Step 4: Start Kafka Producer (background, headless-safe) ────
echo ""
echo -e "${BLUE}[4/6] Starting Kafka crime producer...${NC}"
nohup python kafka/producer_crimes.py > logs/producer.log 2>&1 &
echo $! > logs/producer.pid
sleep 3
echo -e "${GREEN}      ✅ Kafka producer running in background (PID $(cat logs/producer.pid))${NC}"
echo "         Logs: tail -f logs/producer.log"

# ── Step 5: Start Spark Streaming (inside the 'spark' container) ─
echo ""
echo -e "${BLUE}[5/6] Starting Spark Streaming (inside spark container)...${NC}"
nohup docker exec spark spark-submit \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1 \
    --master local[4] \
    /crimescope/spark/stream_processor.py > logs/spark.log 2>&1 &
echo $! > logs/spark.pid
sleep 5
echo -e "${GREEN}      ✅ Spark Streaming running in background (PID $(cat logs/spark.pid))${NC}"
echo "         Logs: tail -f logs/spark.log"

# ── Step 6: Start Streamlit Dashboard (foreground) ──────────────
echo ""
echo -e "${BLUE}[6/6] Starting Streamlit dashboard...${NC}"
echo ""
echo -e "${RED}╔═══════════════════════════════════════════╗${NC}"
echo -e "${RED}║        🔴 CRIMESCOPE AI IS LIVE 🔴        ║${NC}"
echo -e "${RED}╠═══════════════════════════════════════════╣${NC}"
echo -e "${RED}║                                           ║${NC}"
echo -e "${RED}║  Dashboard:  http://<vm-ip>:8501          ║${NC}"
echo -e "${RED}║  Hadoop UI:  http://<vm-ip>:9870          ║${NC}"
echo -e "${RED}║  Spark UI:   http://<vm-ip>:8080          ║${NC}"
echo -e "${RED}║                                           ║${NC}"
echo -e "${RED}║  Ctrl+C stops the dashboard only.         ║${NC}"
echo -e "${RED}║  Run ./stop_demo.sh to stop everything.   ║${NC}"
echo -e "${RED}╚═══════════════════════════════════════════╝${NC}"
echo ""

streamlit run dashboard/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --browser.gatherUsageStats false \
    --theme.base dark \
    --theme.primaryColor "#EF4444" \
    --theme.backgroundColor "#0A0A0A" \
    --theme.secondaryBackgroundColor "#111827" \
    --theme.textColor "#E5E7EB"
