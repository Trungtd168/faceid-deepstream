#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE='nvcr.io/nvidia/deepstream:8.0-gc-triton-devel'
CONTAINER=codex-faceid-multistream-benchmark
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Loi khoi dong: $status"; fi; read -r -p "Nhan Enter de dong..." _' EXIT
printf 'Benchmark 1 va 16 luong; ket qua se duoc luu ke ca khi dong Terminal.\n'
sudo -v
for OLD in codex-faceid-16streams codex-faceid-1streams; do
  if sudo docker container inspect "$OLD" >/dev/null 2>&1; then sudo docker stop -t 5 "$OLD"; fi
done
if sudo docker container inspect "$CONTAINER" >/dev/null 2>&1; then
  echo 'Benchmark dang chay. Khong khoi dong trung.'
  exit 1
fi
sudo docker run --pull=never --rm --gpus all -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  make APP=scripts/faceid_multistream SRC=scripts/faceid_multistream.cpp
[ -f "$ROOT/videos/head-pose-face-detection-female-and-male.mp4.ready" ]
sudo docker run --pull=never --detach --rm --name "$CONTAINER" --gpus all --ipc host \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  /bin/bash /workspace/app/scripts/container_multistream_benchmark.sh
echo 'Da khoi dong. Co the dong cua so nay; container van tu ghi ket qua.'
echo 'Ket qua: videos/multistream-results/run.log'
