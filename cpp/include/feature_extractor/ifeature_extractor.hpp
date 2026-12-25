#pragma once

#include "detection.h"
#include "feature_extractor/types.hpp"
#include <expected>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace feature_extractor {

/**
 * @brief Abstract interface implemented by all feature extractors.
 */
class IFeatureExtractor {
public:
  virtual ~IFeatureExtractor() = default;

  [[nodiscard]] virtual auto warmup() -> std::expected<void, FeatureError> = 0;

  [[nodiscard]] virtual auto extract(const cv::Mat &image) const
      -> std::expected<SingleExtractionResult, FeatureError> = 0;

  [[nodiscard]] virtual auto extract(const std::vector<cv::Mat> &images) const
      -> std::expected<BatchExtractionResult, FeatureError> = 0;

  [[nodiscard]] virtual auto
  extractFromDetections(const cv::Mat &frame,
                        const std::vector<detectiondata::Detection> &detections)
      const -> std::expected<BatchExtractionResult, FeatureError> = 0;

  [[nodiscard]] virtual auto backendName() const -> std::string = 0;
  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;
  [[nodiscard]] virtual auto inputWidth() const noexcept -> int = 0;
  [[nodiscard]] virtual auto inputHeight() const noexcept -> int = 0;
};

} // namespace feature_extractor
