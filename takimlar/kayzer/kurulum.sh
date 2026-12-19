#!/usr/bin/env bash
# T3 Gemstone O1 uzerinde C++17 gercek ucus motorunu (4-TOPS NPU + MPC + MAVLink) derler.
# x86 gelistirme ortaminda TIDL C++ basliklari yoksa Python/ONNXRuntime yoluyla sessizce devam eder.
set -euo pipefail

if [ -f "/usr/include/onnxruntime/include/onnxruntime/core/providers/tidl/tidl_provider_factory.h" ] && command -v g++ >/dev/null 2>&1; then
    echo "[KURULUM] T3 Gemstone O1 C++17 4-TOPS NPU motoru derleniyor..."
    g++ -O3 -std=c++17 -march=armv8-a -pthread src/cpp_tracker/main.cpp \
        -I/usr/include/onnxruntime/include/onnxruntime/core/session \
        -I/usr/include/onnxruntime/include/onnxruntime \
        -I/usr/include/opencv4 \
        -lonnxruntime -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_dnn \
        -o src/gemstone_flight_cpp
    echo "[KURULUM] Derleme tamamlandi: src/gemstone_flight_cpp"
else
    echo "[KURULUM] TIDL C++ basliklari bulunamadi; Python ONNXRuntime degerlendirme modu aktif."
fi
