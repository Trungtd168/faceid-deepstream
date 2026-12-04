#!/usr/bin/env bash
set -euo pipefail
cd /workspace/app
mkdir -p videos/grid-display
exec > videos/grid-display/display.log 2>&1
exec ./scripts/faceid_multistream --video /workspace/app/videos/head-pose-face-detection-female-and-male.mp4 --streams 16 --display --realtime
