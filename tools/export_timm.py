from __future__ import annotations

import argparse
from pathlib import Path

import timm
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Export any timm backbone (num_classes=0) to ONNX")
    parser.add_argument("--model", default="mobilenetv3_small_100", help="timm model name")
    parser.add_argument("--imgsz", type=int, default=224, help="Square input size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--output",
        default="models/onnx/mobilenetv3_small_100.onnx",
        help="Output ONNX file path",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=0)
    model.eval()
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
