#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE='nvcr.io/nvidia/deepstream:8.0-gc-triton-devel'
LOG="$ROOT/videos/benchmark.log"
exec > >(tee "$LOG") 2>&1
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Loi: $status. Xem benchmark.log"; fi; read -r -p "Nhan Enter de dong..." _' EXIT
printf 'Video FaceID benchmark, nguong 0.5. Nhap mat khau Ubuntu de build/chay Docker.\n'
sudo -v
sudo docker run --pull=never --rm -v "$ROOT":/workspace/app -w /workspace/app "$IMAGE" \
  make
VIDEO="$ROOT/videos/face-demographics-walking-and-pause.mp4"
if [ ! -f "$VIDEO.ready" ]; then
  printf '\nVideo dang duoc tai. Cho toi 240 giay...\n'
  for ((attempt=0; attempt<120; attempt++)); do
    [ -f "$VIDEO.ready" ] && break
    sleep 2
  done
  if [ ! -f "$VIDEO.ready" ]; then
    echo 'Video chua tai xong, hay chay lai script sau.'
    exit 1
  fi
fi
if sudo docker container inspect codex-faceid-demo >/dev/null 2>&1; then
  sudo docker stop -t 5 codex-faceid-demo
fi
run_video() {
  sudo docker run --pull=never --rm --name codex-faceid-video --gpus all \
    --network host --ipc host \
    -e "DISPLAY=${DISPLAY:-:0}" -e XAUTHORITY=/tmp/demo.Xauthority \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "${XAUTHORITY:-/run/user/1000/gdm/Xauthority}":/tmp/demo.Xauthority:ro \
    -v "$ROOT":/workspace/app -w /workspace/app \
    "$IMAGE" /workspace/app/deepstream_faceid_cpp --video /workspace/app/videos/face-demographics-walking-and-pause.mp4 "$@"
}
printf '\n=== FPS voi cua so hien thi, khong gioi han toc do ===\n'
run_video
printf '\n=== FPS khong hien thi (--headless), van chay YOLO + ArcFace + OSD ===\n'
run_video --headless
printf '\n=== Ket qua ===\n'
grep '\[BENCHMARK\]' "$LOG" > /dev/tty || true
