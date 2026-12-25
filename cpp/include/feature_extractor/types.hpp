#pragma once

#include "onnx_runtime/onnx_types.hpp"
#include <cstdint>
#include <expected>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "detection.h"

namespace feature_extractor {

using onnx_rt::OnnxError;
using onnx_rt::OnnxUtils;
using onnx_rt::Provider;
using onnx_rt::TrtProfileConfig;

/**
 * @brief Error codes returned by FeatureExtractor-ONNX operations.
 */
enum class FeatureError : std::uint8_t {
  ConfigError,
  InvalidConfig,
  UnknownBackend,
  InvalidBackend,
  InvalidResizeMode,
  InvalidPoolingMode,
  InvalidImage,
  InvalidInput,
  DimensionMismatch,
  InvalidParameter,
  OnnxRuntimeError,
  EmptyModelOutput,
  InvalidOutputShape,
  IoError
};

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
 * @brief Value-returned result for single-image feature extraction.
 */
struct SingleExtractionResult {
  FeatureVector feature;
  Timings timings;
};

/**
 * @brief Value-returned result for batched or detection-crop extraction.
 */
struct BatchExtractionResult {
  std::vector<FeatureVector> features;
  Timings timings;
};

/**
 * @brief Value-returned crop and mask result from detection cropping.
 */
struct CropResult {
  cv::Mat crop;
  detectiondata::Mask mask;
  bool valid{false};
};

/**
 * @brief Utility helpers for FeatureError, ResizeMode, and PoolingMode.
 */
class FeatureTypeUtils {
public:
  [[nodiscard]] static constexpr auto errorToString(FeatureError error) noexcept
      -> std::string_view {
    switch (error) {
    case FeatureError::ConfigError:
      return "Configuration loading failed";
    case FeatureError::InvalidConfig:
      return "Invalid feature extractor configuration";
    case FeatureError::UnknownBackend:
      return "Unknown feature extractor backend";
    case FeatureError::InvalidBackend:
      return "Invalid backend registration";
    case FeatureError::InvalidResizeMode:
      return "Unsupported resize_mode (expected stretch, letterbox, or center_crop)";
    case FeatureError::InvalidPoolingMode:
      return "Unsupported pooling mode (expected none, cls, mean, mask_mean, or cls_and_mean)";
    case FeatureError::InvalidImage:
      return "Input image is empty or has unsupported channels";
    case FeatureError::InvalidInput:
      return "Invalid input tensor or batch";
    case FeatureError::DimensionMismatch:
      return "Embedding dimensions do not match";
    case FeatureError::InvalidParameter:
      return "Invalid numeric parameter";
    case FeatureError::OnnxRuntimeError:
      return "ONNX Runtime operation failed";
    case FeatureError::EmptyModelOutput:
      return "Model produced no outputs";
    case FeatureError::InvalidOutputShape:
      return "Unexpected model output tensor shape or type";
    case FeatureError::IoError:
      return "File I/O operation failed";
    }
    return "Unknown feature extractor error";
  }

  [[nodiscard]] static auto resizeModeFromString(std::string_view mode)
      -> std::expected<ResizeMode, FeatureError>;

  [[nodiscard]] static constexpr auto
  resizeModeToString(ResizeMode mode) noexcept -> std::string_view {
    switch (mode) {
    case ResizeMode::STRETCH:
      return "stretch";
    case ResizeMode::LETTERBOX:
      return "letterbox";
    case ResizeMode::CENTER_CROP:
      return "center_crop";
    }
    return "letterbox";
  }

  [[nodiscard]] static auto poolingModeFromString(std::string_view mode)
      -> std::expected<PoolingMode, FeatureError>;

  [[nodiscard]] static constexpr auto
  poolingModeToString(PoolingMode mode) noexcept -> std::string_view {
    switch (mode) {
    case PoolingMode::NONE:
      return "none";
    case PoolingMode::CLS:
      return "cls";
    case PoolingMode::MEAN:
      return "mean";
    case PoolingMode::MASK_MEAN:
      return "mask_mean";
    case PoolingMode::CLS_AND_MEAN:
      return "cls_and_mean";
    }
    return "none";
  }

private:
  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;
};

} // namespace feature_extractor
