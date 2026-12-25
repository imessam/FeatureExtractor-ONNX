# Export Tools

All export tools emit ONNX graphs with dynamic batch dimension (`batch`) and input name `"input"`.

## DINOv2 / DINOv2-reg (`tools/export_dinov2.py`)

```bash
# CLS embedding [B, D]
uv run python tools/export_dinov2.py \
  --model vit_small_patch14_reg4_dinov2.lvd142m \
  --imgsz 140 \
  --output models/onnx/dinov2_vits14_reg.onnx

# Full sequence tokens [B, T, D] for MEAN / CLS_AND_MEAN / MASK_MEAN pooling
uv run python tools/export_dinov2.py \
  --model vit_small_patch14_reg4_dinov2.lvd142m \
  --imgsz 140 --output-tokens \
  --output models/onnx/dinov2_vits14_reg_tokens.onnx
```

## Generic `timm` Backbones (`tools/export_timm.py`)

```bash
uv run python tools/export_timm.py \
  --model mobilenetv3_small_100 \
  --imgsz 224 \
  --output models/onnx/mobilenetv3_small_100.onnx
```

## OSNet (`tools/export_osnet.py`)

Requires `torchreid`:

```bash
uv run python tools/export_osnet.py --arch osnet_x0_25 --output models/onnx/osnet_x0_25.onnx
```

## FP16 Conversion (`tools/export_fp16.py`)

```bash
uv run python tools/export_fp16.py \
  --input models/onnx/dinov2_vits14_reg.onnx \
  --output models/onnx/dinov2_vits14_reg_fp16.onnx \
  --no-keep-io-types
```
