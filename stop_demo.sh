#!/bin/bash
# Stops the background Kafka producer + Spark streaming job started by
# start_demo.sh, then brings the Docker stack down.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Producer runs on the host -- its PID file is enough to stop it.
if [ -f "logs/producer.pid" ]; then
    pid=$(cat "logs/producer.pid")
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" && echo "✅ Stopped producer (PID $pid)"
    fi
    rm -f "logs/producer.pid"
fi

# Spark job runs INSIDE the 'spark' container -- killing the host-side
# `docker exec` wrapper doesn't reliably stop the actual JVM process
# inside the container, so target it there by name instead.
if docker exec spark pkill -f stream_processor.py 2>/dev/null; then
    echo "✅ Stopped Spark streaming job (inside spark container)"
fi
rm -f logs/spark.pid

docker compose down
echo "✅ Docker services stopped"
