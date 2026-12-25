# Configuration

All extractors load YAML presets via shared `libs/Config` (`ConfigLoader`) and respect the `FEATURE_BACKEND` environment variable (`dinov2`, `osnet`, `clip`, or `generic`).

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_path` | string | *(required)* | Path to ONNX model (resolved relative to CWD or repo root) |
| `device` | string | `gpu` | `gpu` or `cpu` |
| `provider` | string | `auto` | `auto`, `tensorrt`, `cuda`, or `cpu` |
| `trt_cache_path` | string | `""` | TensorRT FP16 engine cache directory |
| `input_width` / `input_height` | int | `0` | Overrides dynamic input dimensions (`0` uses model metadata/backend fallback) |
| `max_batch_size` | int | `32` | Max chunk size and TRT profile max batch |
| `opt_batch_size` | int | `16` | TRT profile optimal batch |
| `resize_mode` | string | backend default | `stretch`, `letterbox`, or `center_crop` |
| `pooling` | string | `none` | `none`, `cls`, `mean`, `mask_mean`, or `cls_and_mean` |
| `l2_normalize` | bool | `true` | L2-normalize output embeddings |
| `min_box_size` | int | `16` | Minimum bounding box width/height for `extractFromDetections` |
| `crop_padding` | float | `0.0` | Fractional symmetric crop expansion around boxes |
| `mean` / `std` | csv float3 | backend default | Channel normalization constants (e.g. `"0.5,0.5,0.5"` for SigLIP) |
| `patch_size` | int *(extra)* | `14` | DINOv2 ViT patch stride |
| `num_prefix_tokens` | int *(extra)* | `1` (`5` in YAML) | Non-patch prefix tokens (CLS + register tokens) skipped during mean/mask pooling |

Presets live in `configs/config_{dinov2,osnet,clip,generic}.yaml`.
