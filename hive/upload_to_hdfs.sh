#!/usr/bin/env bash
# ============================================================
# CRIMESCOPE AI — Upload raw CSV into HDFS
# ============================================================
# FIX (see FIXES.md #2): spark/hive_loader.py reads from
#   hdfs://namenode:9000/crimescope/raw/chicago/
# but NOTHING in the original project ever put the CSV there --
# there was no `hdfs dfs -put` anywhere in any script. So
# hive_loader.py failed on a fresh checkout with a
# "Path does not exist" error, and the only way around it was to
# know to run this command by hand (which wasn't documented).
#
# This script is that missing step. Run it once (after
# `docker compose up -d` and before `spark-submit spark/hive_loader.py`):
#
#   bash hive/upload_to_hdfs.sh
#
# It's also now called automatically by start_demo.sh when you pass
# the --with-hive flag.
set -e

CSV_LOCAL="${1:-data/Crimes_-_2001_to_Present.csv}"
HDFS_DIR="/crimescope/raw/chicago"

if [ ! -f "$CSV_LOCAL" ]; then
    echo "❌ $CSV_LOCAL not found."
    echo "   Download the Kaggle dataset first: "
    echo "   https://www.kaggle.com/datasets/utkarshx27/crimes-2001-to-present"
    exit 1
fi

echo "Creating HDFS directory $HDFS_DIR ..."
docker exec namenode hdfs dfs -mkdir -p "$HDFS_DIR"

echo "Copying $CSV_LOCAL into the namenode container ..."
docker cp "$CSV_LOCAL" namenode:/tmp/chicago_crimes.csv

echo "Uploading into HDFS at $HDFS_DIR ..."
docker exec namenode hdfs dfs -put -f /tmp/chicago_crimes.csv "$HDFS_DIR/"

echo "✅ Uploaded. Verifying:"
docker exec namenode hdfs dfs -ls "$HDFS_DIR"

echo ""
echo "You can now run: docker exec spark spark-submit /crimescope/spark/hive_loader.py"
