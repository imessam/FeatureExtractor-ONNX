# Installation

## System Prerequisites

- CMake >= 3.15 and a C++20 compiler (GCC 11+, Clang 14+)
- OpenCV (`libopencv-dev`)
- `yaml-cpp` (`libyaml-cpp-dev`)
- GoogleTest (`libgtest-dev`, optional — auto-fetched if missing when `ENABLE_TESTS=ON`)
- ONNX Runtime SDK (`v1.17+`, e.g., `/opt/onnxruntime` or pass `-DONNXRUNTIME_ROOT_DIR=...`)
- Python >= 3.10 and `uv`

## Build C++20 Library, Examples, Benchmarks, and Tests

```bash
cmake -S cpp -B cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON \
  -DENABLE_EXAMPLES=ON \
  -DENABLE_BENCHMARKS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure
```

## Install Python Environment

```bash
uv sync --extra export --extra test --extra docs
```

Optional external `imessam/Logger` integration is controlled via `-DUSE_EXTERNAL_LOGGER=ON` (falls back to built-in thread-safe header-only logger when absent).
