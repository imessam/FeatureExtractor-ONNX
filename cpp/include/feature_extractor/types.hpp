#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace feature_extractor {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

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

[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;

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

/**
 * @brief Dynamic-batch optimization profile passed to TensorRT V2 provider.
 */
struct TrtProfileConfig {
  int min_batch{1};
  int opt_batch{16};
  int max_batch{32};
  int channels{3};
  int height{0};
  int width{0};
  std::string input_name{"input"};
};

} // namespace feature_extractor
