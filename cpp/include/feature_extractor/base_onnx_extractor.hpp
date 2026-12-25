#pragma once

#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/ifeature_extractor.hpp"
#include "feature_extractor/onnx_runtime.hpp"
#include <array>
#include <chrono>
#include <expected>
#include <memory>
#include <string>
#include <vector>

namespace feature_extractor {

/**
 * @brief Template Method base class owning dynamic-batch ONNX Runtime session,
 * mini-batch chunking, crop/mask extraction, L2 normalization, and timings.
 */
class BaseOnnxExtractor : public IFeatureExtractor {
public:
  [[nodiscard]] auto warmup() -> std::expected<void, FeatureError> override;

  [[nodiscard]] auto extract(const cv::Mat &image) const
      -> std::expected<SingleExtractionResult, FeatureError> final;

  [[nodiscard]] auto extract(const std::vector<cv::Mat> &images) const
      -> std::expected<BatchExtractionResult, FeatureError> final;

  [[nodiscard]] auto
  extractFromDetections(const cv::Mat &frame,
                        const std::vector<detectiondata::Detection> &detections)
      const -> std::expected<BatchExtractionResult, FeatureError> final;

  [[nodiscard]] auto backendName() const -> std::string final;
  [[nodiscard]] auto activeProvider() const -> std::string final;
  [[nodiscard]] auto inputWidth() const noexcept -> int final;
  [[nodiscard]] auto inputHeight() const noexcept -> int final;

protected:
  explicit BaseOnnxExtractor(std::string backend_name);

  [[nodiscard]] auto
  initializeBase(const FeatureConfig &config,
                 const std::array<float, 3> &default_mean,
                 const std::array<float, 3> &default_std, int fallback_height,
                 int fallback_width, ResizeMode default_resize_mode)
      -> std::expected<void, FeatureError>;

  [[nodiscard]] virtual auto
  poolOutput(const std::vector<cv::Mat> &outputs, int batch_idx,
             const detectiondata::Mask &mask) const
      -> std::expected<std::vector<float>, FeatureError> = 0;

  [[nodiscard]] auto inputChannels() const noexcept -> int {
    return input_channels_;
  }
  [[nodiscard]] auto poolingMode() const noexcept -> PoolingMode {
    return pooling_mode_;
  }
  [[nodiscard]] auto resizeMode() const noexcept -> ResizeMode {
    return resize_mode_;
  }

private:
  [[nodiscard]] auto runChunk(
      const std::vector<cv::Mat> &crops,
      const std::vector<detectiondata::Mask> &masks) const
      -> std::expected<BatchExtractionResult, FeatureError>;

  [[nodiscard]] static auto
  elapsedMs(std::chrono::steady_clock::time_point start,
            std::chrono::steady_clock::time_point end) -> float;

  [[nodiscard]] static auto resolveProjectPath(const std::string &path)
      -> std::string;

  std::string backend_name_;
  std::unique_ptr<OnnxRuntimeSession> session_;
  std::array<float, 3> mean_{};
  std::array<float, 3> std_dev_{};
  ResizeMode resize_mode_{ResizeMode::LETTERBOX};
  PoolingMode pooling_mode_{PoolingMode::NONE};
  bool l2_normalize_{true};
  int max_batch_size_{DEFAULT_MAX_BATCH};
  int min_box_size_{DEFAULT_MIN_BOX};
  float crop_padding_{0.0F};
  int input_channels_{DEFAULT_CHANNELS};
  int input_height_{0};
  int input_width_{0};

  static constexpr size_t TENSOR_DIMS_4D = 4U;
  static constexpr size_t CHANNEL_DIM_IDX = 1U;
  static constexpr size_t HEIGHT_DIM_IDX = 2U;
  static constexpr size_t WIDTH_DIM_IDX = 3U;
  static constexpr double NS_PER_MS = 1.0e6;
  static constexpr int MIN_BATCH_ONE = 1;
  static constexpr int DEFAULT_MAX_BATCH = 32;
  static constexpr int DEFAULT_MIN_BOX = 16;
  static constexpr int DEFAULT_CHANNELS = 3;
  static constexpr const char *LOG_TAG = "BaseOnnxExtractor";
};

} // namespace feature_extractor
