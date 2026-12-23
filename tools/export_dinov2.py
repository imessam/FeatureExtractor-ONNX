from __future__ import annotations

import argparse
from pathlib import Path

import timm
import torch


class _TokenWrapper(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module, output_tokens: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.output_tokens = output_tokens

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.output_tokens:
            return self.backbone.forward_features(pixel_values)
        return self.backbone(pixel_values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DINOv2 / DINOv2-reg to ONNX")
    parser.add_argument(
        "--model",
        default="vit_small_patch14_reg4_dinov2.lvd142m",
        help="timm model name",
    )
    parser.add_argument("--imgsz", type=int, default=140, help="Square input size (multiple of 14)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--output",
        default="models/onnx/dinov2_vits14_reg.onnx",
        help="Output ONNX file path",
    )
    parser.add_argument(
        "--output-tokens",
        action="store_true",
        help="Export full [B, T, D] token sequence via forward_features instead of [B, D] CLS embedding",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Export randomly initialized weights (offline testing)",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    backbone = timm.create_model(
        args.model,
        pretrained=not args.no_pretrained,
        num_classes=0,
        img_size=args.imgsz,
        dynamic_img_size=True,
    )
    backbone.eval()
    model = _TokenWrapper(backbone, args.output_tokens).eval()
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)

    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs)

    print(f"Exported {args.model} ({args.imgsz}x{args.imgsz}) -> {out_path}")


if __name__ == "__main__":
    main()
