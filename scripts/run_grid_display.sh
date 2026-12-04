#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE='nvcr.io/nvidia/deepstream:8.0-gc-triton-devel'
CONTAINER=codex-faceid-grid-display
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Khoi dong that bai: $status"; fi; read -r -p "Nhan Enter de dong Terminal..." _' EXIT
printf 'Mo man hinh DeepStream 4x4, 16 video voi FPS tung o.\n'
sudo -v
mkdir -p "$ROOT/videos/grid-display"
if sudo docker container inspect "$CONTAINER" >/dev/null 2>&1; then
  echo 'Cua so 16 video da dang chay.'
  exit 0
fi
printf 'Dang build...\n'
if ! sudo docker run --pull=never --rm --gpus all -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  make APP=scripts/faceid_multistream SRC=scripts/faceid_multistream.cpp > "$ROOT/videos/grid-display/build.log" 2>&1; then
  cat "$ROOT/videos/grid-display/build.log"
  exit 1
fi
printf 'Kiem tra che do benchmark 1 luong...\n'
sudo docker run --pull=never --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  /workspace/app/scripts/faceid_multistream --video /workspace/app/videos/head-pose-face-detection-female-and-male.mp4 --streams 1 \
  > "$ROOT/videos/grid-display/smoke.log" 2>&1
grep '\[RESULT\].*complete=1.*total_frames=1719' "$ROOT/videos/grid-display/smoke.log"
AUTHORITY="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}"
[ -f "$AUTHORITY" ]
sudo docker run --pull=never --detach --rm --name "$CONTAINER" --gpus all --ipc host \
  -e "DISPLAY=${DISPLAY:-:0}" -e XAUTHORITY=/tmp/demo.Xauthority \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
  -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$AUTHORITY":/tmp/demo.Xauthority:ro \
  -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  /bin/bash /workspace/app/scripts/container_grid_display.sh
printf 'Da mo luoi 4x4. Co the dong Terminal; cua so video van chay.\n'
printf 'Log: videos/grid-display/display.log\n'
