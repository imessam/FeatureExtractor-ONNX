#pragma once

#include "onnx_runtime/onnx_types.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace feature_extractor {

using onnx_rt::Provider;
using onnx_rt::TrtProfileConfig;
using onnx_rt::providerFromString;
using onnx_rt::providerToString;

/**
 * @brief Image resize / crop preprocessing mode.
 */
enum class ResizeMode : std::uint8_t { STRETCH, LETTERBOX, CENTER_CROP };

/**
 * @brief Token pooling mode for 3D sequence outputs [B, T, D].
 */
enum class PoolingMode : std::uint8_t {
  NONE,
  CLS,
  MEAN,
  MASK_MEAN,
  CLS_AND_MEAN
};

[[nodiscard]] auto resizeModeFromString(std::string_view mode) -> ResizeMode;
[[nodiscard]] auto resizeModeToString(ResizeMode mode) -> std::string_view;

[[nodiscard]] auto poolingModeFromString(std::string_view mode) -> PoolingMode;
[[nodiscard]] auto poolingModeToString(PoolingMode mode) -> std::string_view;

/**
 * @brief Per-stage latency measurements in milliseconds.
 */
struct Timings {
  float preprocess{0.0F};
  float ort_run{0.0F};
  float postprocess{0.0F};
  float total{0.0F};
};

/**
 * @brief Extracted embedding vector with validity flag (for filtered crops).
 */
struct FeatureVector {
  std::vector<float> data;
  bool valid{false};
};

} // namespace feature_extractor
