#!/usr/bin/env bash
set -euo pipefail
cd /workspace/app
RESULTS=/workspace/app/videos/multistream-results
mkdir -p "$RESULTS"
exec > "$RESULTS/run.log" 2>&1
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "BENCHMARK_FAILED exit=$status"; fi' EXIT
for STREAMS in 1 16; do
  echo "=== BEGIN streams=$STREAMS $(date -Iseconds) ==="
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,utilization.decoder,temperature.gpu --format=csv -l 1 > "$RESULTS/gpu-$STREAMS.csv" &
  MONITOR=$!
  set +e
  timeout --signal=TERM --kill-after=15s 420s ./scripts/faceid_multistream \
    --video /workspace/app/videos/head-pose-face-detection-female-and-male.mp4 --streams "$STREAMS" \
    > "$RESULTS/$STREAMS-streams.log" 2>&1
  STATUS=$?
  kill "$MONITOR" 2>/dev/null
  wait "$MONITOR" 2>/dev/null
  set -e
  grep -E '\[RESULT\]|\[STREAM\]|\[ERROR\]' "$RESULTS/$STREAMS-streams.log" || true
  echo "=== END streams=$STREAMS exit=$STATUS ==="
  if [ "$STATUS" -ne 0 ]; then exit "$STATUS"; fi
done
echo BENCHMARK_COMPLETE
