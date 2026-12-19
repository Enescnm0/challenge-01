#!/usr/bin/env bash
set -euo pipefail

export SOC="${SOC:-j722s}"
export DEVICE_NAME="${DEVICE_NAME:-AM67A}"
export TIDL_CORE_NUMBER="${TIDL_CORE_NUMBER:-1}"

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --model model/gemstone_o1_tidl_yolov8n_320_relu_npu.onnx \
    --artifacts model/tidl_artifacts_am67a_320_relu
