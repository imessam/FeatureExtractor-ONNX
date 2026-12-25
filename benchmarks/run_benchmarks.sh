#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ITERATIONS=20
WARMUP=2
SLEEP_MS=0
BATCH_SIZES="1 8"
DEVICE="cpu"
ORT_ROOT=""
OUTPUT_DIR="benchmarks/results"
VERBOSE=0

while getopts "n:c:s:b:d:r:o:vh" opt; do
  case "${opt}" in
    n) ITERATIONS="${OPTARG}" ;;
    c) WARMUP="${OPTARG}" ;;
    s) SLEEP_MS="${OPTARG}" ;;
    b) BATCH_SIZES="${OPTARG}" ;;
    d) DEVICE="${OPTARG}" ;;
    r) OUTPUT_DIR="${OPTARG}" ;;
    o) ORT_ROOT="${OPTARG}" ;;
    v) VERBOSE=1 ;;
    h)
      echo "Usage: $0 [-n iters] [-c warmup] [-s sleep_ms] [-b \"1 8\"] [-d cpu|gpu] [-r out_dir] [-o ORT_ROOT] [-v]"
      exit 0
      ;;
    *) exit 1 ;;
  esac
done

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_DIR}"

if [[ -z "$(find models/onnx -maxdepth 1 -name '*.onnx' 2>/dev/null)" ]]; then
  echo "models/onnx/ is empty; exporting default DINOv2 model..."
  uv run python tools/export_dinov2.py \
    --model vit_small_patch14_reg4_dinov2.lvd142m \
    --imgsz 140 \
    --output models/onnx/dinov2_vits14_reg.onnx
fi

if [[ ! -x "cpp/build/benchmarks/feature_benchmark" ]]; then
  CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DENABLE_BENCHMARKS=ON)
  if [[ -n "${ORT_ROOT}" ]]; then
    CMAKE_ARGS+=(-DONNXRUNTIME_ROOT_DIR="${ORT_ROOT}")
  fi
  cmake -S cpp -B cpp/build "${CMAKE_ARGS[@]}"
  cmake --build cpp/build --target feature_benchmark -j"$(nproc)"
fi

detect_backend() {
  local fname="$1"
  case "${fname}" in
    *dinov2*) echo "dinov2" ;;
    *osnet*) echo "osnet" ;;
    *clip*|*siglip*) echo "clip" ;;
    *) echo "generic" ;;
  esac
}

for model_path in models/onnx/*.onnx; do
  [[ -f "${model_path}" ]] || continue
  model_file="$(basename "${model_path}")"
  model_stem="${model_file%.onnx}"
  backend="$(detect_backend "${model_file}")"

  for bs in ${BATCH_SIZES}; do
    [[ "${VERBOSE}" -eq 1 ]] && echo "Benchmarking ${model_file} (backend=${backend}, bs=${bs})..."

    ./cpp/build/benchmarks/feature_benchmark \
      --backend "${backend}" \
      --model "${model_path}" \
      --device "${DEVICE}" \
      --batch-size "${bs}" \
      --iterations "${ITERATIONS}" \
      --warmup "${WARMUP}" \
      --sleep "${SLEEP_MS}" \
      --input assets/drone_street.jpg \
      --output "${OUTPUT_DIR}/${model_stem}_cpp_bs${bs}.json"

    PYTHONPATH="python:libs/OnnxRuntime/python:libs/Config/python:libs/DetectionData/python" \
      uv run python python/benchmarks/benchmark.py \
      --backend "${backend}" \
      --model "${model_path}" \
      --device "${DEVICE}" \
      --batch-size "${bs}" \
      --iterations "${ITERATIONS}" \
      --warmup "${WARMUP}" \
      --sleep "${SLEEP_MS}" \
      --input assets/drone_street.jpg \
      --output "${OUTPUT_DIR}/${model_stem}_py_bs${bs}.json"
  done
done

python3 benchmarks/generate_report.py --input-dir "${OUTPUT_DIR}" --output "${OUTPUT_DIR}/results.md"
