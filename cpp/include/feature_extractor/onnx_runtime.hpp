#pragma once

#include "onnx_runtime/onnx_runtime.hpp"

namespace feature_extractor {

using onnx_rt::OnnxError;
using onnx_rt::OnnxRuntimeSession;
using onnx_rt::OnnxUtils;
using onnx_rt::Provider;
using onnx_rt::TrtProfileConfig;

} // namespace feature_extractor
