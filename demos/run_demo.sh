#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEVICE="cpu"
ORT_ROOT=""
MODEL_PATH=""
BACKEND="dinov2"

while getopts "d:o:m:b:h" opt; do
  case "${opt}" in
    d) DEVICE="${OPTARG}" ;;
    o) ORT_ROOT="${OPTARG}" ;;
    m) MODEL_PATH="${OPTARG}" ;;
    b) BACKEND="${OPTARG}" ;;
    h)
      echo "Usage: $0 [-d cpu|gpu] [-o ORT_ROOT] [-m MODEL_PATH] [-b BACKEND]"
      exit 0
      ;;
    *) exit 1 ;;
  esac
done

cd "${REPO_ROOT}"

if [[ -z "${MODEL_PATH}" ]]; then
  if [[ -f "models/onnx/dinov2_vits14_reg.onnx" ]]; then
    MODEL_PATH="models/onnx/dinov2_vits14_reg.onnx"
  else
    MODEL_PATH="$(find models/onnx -maxdepth 1 -name '*.onnx' | sort | head -n 1 || true)"
  fi
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "No ONNX model found in models/onnx/. Export one first with tools/export_dinov2.py."
  exit 1
fi

if [[ ! -x "cpp/build/examples/feature_demo" ]]; then
  CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=ON)
  if [[ -n "${ORT_ROOT}" ]]; then
    CMAKE_ARGS+=(-DONNXRUNTIME_ROOT_DIR="${ORT_ROOT}")
  fi
  cmake -S cpp -B cpp/build "${CMAKE_ARGS[@]}"
  cmake --build cpp/build --target feature_demo -j"$(nproc)"
fi

echo "=== Running C++ feature_demo ==="
./cpp/build/examples/feature_demo \
  --backend "${BACKEND}" \
  --model "${MODEL_PATH}" \
  --device "${DEVICE}" \
  --image assets/drone_street.jpg \
  --output output/demo_feature_cpp.jpg

echo "=== Running Python demo.py ==="
PYTHONPATH="python:libs/OnnxRuntime/python:libs/Config/python:libs/DetectionData/python" \
  uv run python python/demo.py \
  --backend "${BACKEND}" \
  --model "${MODEL_PATH}" \
  --device "${DEVICE}" \
  --image assets/drone_street.jpg \
  --output output/demo_feature_py.jpg
