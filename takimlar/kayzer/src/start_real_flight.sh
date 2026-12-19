#!/usr/bin/env bash
# T3 Gemstone O1 Obsidian — Saf C++17 Gercek Ucus (IMX296 + 4-TOPS NPU + MPC + ArduCopter + Donmasiz H.264 HUD)
# Kullanim:
#   sudo CONF=0.40 ./start_real_flight.sh [YER_ISTASYONU_IP] [UDP_PORT]
#   sudo CONF=0.45 ZOOM=0 ./start_real_flight.sh 192.168.0.23 5000
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "[HATA] 4-TOPS NPU (/dev/mem) erisimi icin sudo ile calistirin:"
    echo "  sudo $0 [YER_ISTASYONU_IP] [UDP_PORT]"
    exit 1
fi

source /opt/t3-edgeai-env
export SOC=j722s
export DEVICE_NAME=AM67A
export TIDL_CORE_NUMBER="${TIDL_CORE_NUMBER:-1}"
ulimit -n 10240 2>/dev/null || true

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f "${APP_DIR}/gemstone_flight_cpp" ] && [ -f "/home/gemstone/gemstone_hil_runtime/gemstone_flight_cpp" ]; then
    APP_DIR="/home/gemstone/gemstone_hil_runtime"
fi
cd "$APP_DIR"

# Eski kamera, GStreamer veya HIL sureclerini temizle
pkill -f '[h]il_gemstone_node.py' 2>/dev/null || true
pkill -INT -x gemstone_flight_cpp 2>/dev/null || true
sleep 0.3
pkill -9 -x gemstone_flight_cpp 2>/dev/null || true
pkill -9 -x imx296_phone_isp 2>/dev/null || true
pkill -9 -x imx296_60fps 2>/dev/null || true
pkill -9 -x imx296_fast_fov 2>/dev/null || true
pkill -9 -x gst-launch-1.0 2>/dev/null || true

# IMX296 acilista -121 ile zaman asimina ugradiysa otomatik yeniden yukle
if ! media-ctl -p -d /dev/media0 2>/dev/null | grep -q "imx296"; then
    echo "[KAMERA] IMX296 yeniden yukleniyor (rmmod/modprobe)..."
    rmmod imx296 2>/dev/null || true
    sleep 0.4
    modprobe imx296 2>/dev/null || true
    sleep 0.5
fi

SSH_CLIENT_VAL="${SSH_CLIENT:-}"
DEFAULT_IP="${SSH_CLIENT_VAL%% *}"
GCS_IP="${1:-${GCS_IP:-${DEFAULT_IP:-}}}"
GCS_PORT="${2:-${GCS_PORT:-5000}}"
CAM_SOURCE="${CAM_SOURCE:-/home/gemstone/imx296-setup/imx296_fast_fov}"
CONF_THRES="${CONF:-0.50}"
NPU_CORES="${NPU_CORES:-2}"
ZOOM_MODE="${ZOOM:-1}"
AUTO_ARM="${AUTO_ARM:-1}"
AUTO_TAKEOFF="${AUTO_TAKEOFF:-1}"
BENCH_NOGPS="${BENCH_NOGPS:-0}"
DESIRED_DIST="${DESIRED_DIST:-7.0}"
MAX_ALT="${MAX_ALT:-15.0}"
RECOVER_ALT="${RECOVER_ALT:-10.0}"

EXTRA_ARGS=()
if [ -n "$GCS_IP" ]; then
    EXTRA_ARGS+=(--stream-gcs-ip "$GCS_IP" --stream-gcs-port "$GCS_PORT")
fi
if [ "$ZOOM_MODE" = "0" ]; then
    EXTRA_ARGS+=(--no-zoom)
else
    EXTRA_ARGS+=(--adaptive-zoom)
fi
if [ "$AUTO_ARM" = "0" ]; then
    EXTRA_ARGS+=(--no-auto-arm)
else
    EXTRA_ARGS+=(--auto-arm)
fi
if [ "$AUTO_TAKEOFF" = "0" ]; then
    EXTRA_ARGS+=(--no-auto-takeoff)
else
    EXTRA_ARGS+=(--auto-takeoff)
fi
if [ "$BENCH_NOGPS" = "1" ]; then
    EXTRA_ARGS+=(--bench-nogps)
fi

exec "${APP_DIR}/gemstone_flight_cpp" \
    --model models/gemstone_o1_tidl_yolov8n_320_relu_npu.onnx \
    --tidl-artifacts models/tidl_artifacts_am67a_320_relu \
    --npu-cores "$NPU_CORES" \
    --imgsz 320 \
    --conf "$CONF_THRES" \
    --desired-dist "$DESIRED_DIST" \
    --max-alt "$MAX_ALT" \
    --recover-alt "$RECOVER_ALT" \
    --cam-bin "$CAM_SOURCE" \
    "${EXTRA_ARGS[@]}" \
    "${@:3}"
