from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _build_osnet(arch: str, pretrained: bool) -> torch.nn.Module:
    try:
        import torchreid  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OSNet export requires torchreid. Install with `pip install torchreid` "
            "or pass a FastReID checkpoint."
        ) from exc
    model = torchreid.models.build_model(name=arch, num_classes=1000, pretrained=pretrained)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OSNet Re-ID backbone to ONNX")
    parser.add_argument("--arch", default="osnet_x0_25", help="OSNet architecture name")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--output", default="models/onnx/osnet_x0_25.onnx")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = _build_osnet(args.arch, pretrained=not args.no_pretrained)
    dummy = torch.randn(1, 3, args.height, args.width)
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

    print(f"Exported {args.arch} ({args.height}x{args.width}) -> {out_path}")


if __name__ == "__main__":
    main()
