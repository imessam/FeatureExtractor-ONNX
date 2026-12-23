#pragma once

#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/ifeature_extractor.hpp"
#include "feature_extractor/onnx_runtime.hpp"
#include <array>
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
  BaseOnnxExtractor(const FeatureConfig &config, std::string backend_name,
                    const std::array<float, 3> &default_mean,
                    const std::array<float, 3> &default_std,
                    int fallback_height, int fallback_width,
                    ResizeMode default_resize_mode);

  void warmup() override;

  void extract(const cv::Mat &image, FeatureVector &feature,
               Timings &timings) const final;

  void extract(const std::vector<cv::Mat> &images,
               std::vector<FeatureVector> &features,
               Timings &timings) const final;

  void extractFromDetections(
      const cv::Mat &frame,
      const std::vector<detectiondata::Detection> &detections,
      std::vector<FeatureVector> &features, Timings &timings) const final;

  [[nodiscard]] auto backendName() const -> std::string final;
  [[nodiscard]] auto activeProvider() const -> std::string final;
  [[nodiscard]] auto inputWidth() const noexcept -> int final;
  [[nodiscard]] auto inputHeight() const noexcept -> int final;

protected:
  [[nodiscard]] virtual auto
  poolOutput(const std::vector<cv::Mat> &outputs, int batch_idx,
             const detectiondata::Mask &mask) const -> std::vector<float> = 0;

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
  void runChunk(const std::vector<cv::Mat> &crops,
                const std::vector<detectiondata::Mask> &masks,
                std::vector<FeatureVector> &out_features,
                Timings &accum_timings) const;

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
  int input_channels_{3};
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
};

} // namespace feature_extractor
