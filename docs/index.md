# FeatureExtractor-ONNX

Multi-model feature extraction and Re-ID embedding library for **C++23** and **Python**, powered by **ONNX Runtime** with dynamic batching, TensorRT V2 optimization profiles, FP16 I/O support, `std::expected` error handling, and exact PyTorch ↔ Python ↔ C++ numerical parity.

## Supported Backends

| Backend | Env Value | Target Models | Default Resize | Default Normalization |
| :--- | :--- | :--- | :--- | :--- |
| `ExtractorDinov2` | `dinov2` | DINOv2 / DINOv2-reg ViT-S/14, ViT-B/14 | `letterbox` | ImageNet |
| `ExtractorOsnet` | `osnet` | OSNet / FastReID CNNs (`256×128`) | `stretch` | ImageNet |
| `ExtractorClip` | `clip` | CLIP / SigLIP / MobileCLIP encoders | `center_crop` | CLIP (overridable in YAML) |
| `ExtractorGeneric` | `generic` | `timm` / `torchvision` backbones | `letterbox` | ImageNet |

## Ecosystem Integration

- **`DetectionCPP`**: provides `detectiondata::Detection` (and optional segmentation masks) via shared `libs/DetectionData`.
- **`FeatureExtractor-ONNX`**: crops valid detections, batches them through ONNX Runtime, optionally pools patch tokens with segmentation masks (`mask_mean`), L2-normalizes embeddings, and computes cosine distance matrices for tracking association.
- **`MultiTrackingCPP`**: consumes embeddings and `Similarity::computeCosineDistanceMatrix(...)` inside Kalman + Hungarian/ByteTrack/BoT-SORT association loops.
