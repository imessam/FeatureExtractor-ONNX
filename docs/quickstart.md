# Quickstart

## 1. Export a Real Model

```bash
uv run python tools/export_dinov2.py \
  --model vit_small_patch14_reg4_dinov2.lvd142m \
  --imgsz 140 \
  --output models/onnx/dinov2_vits14_reg.onnx
```

## 2. Extract Embeddings from the CLI

```bash
./cpp/build/examples/feature_extract_cli \
  --backend dinov2 \
  --model models/onnx/dinov2_vits14_reg.onnx \
  --device cpu \
  --images assets/drone_street.jpg \
  --save-json output/embeddings.json
```

## 3. Run the Visualization Demos

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

## 4. Run Tests & Benchmarks

```bash
ctest --test-dir cpp/build --output-on-failure
uv run pytest python/tests/ -q
uv run pytest tests/test_equivalence.py -s
bash benchmarks/run_benchmarks.sh -d cpu -n 20 -c 5 -b "1 8" -o /path/to/onnxruntime
```
