from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnxconverter_common import float16


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP32 ONNX model to FP16")
    parser.add_argument("--input", required=True, help="Input FP32 ONNX model path")
    parser.add_argument("--output", required=True, help="Output FP16 ONNX model path")
    parser.add_argument(
        "--no-keep-io-types",
        action="store_true",
        help="Convert model input/output tensors to FP16 as well",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(args.input)
    model_fp16 = float16.convert_float_to_float16(
        model, keep_io_types=not args.no_keep_io_types
    )
    onnx.save(model_fp16, str(out_path))
    print(f"Converted {args.input} -> {out_path} (keep_io_types={not args.no_keep_io_types})")


if __name__ == "__main__":
    main()
