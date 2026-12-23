#pragma once

#include "detection.h"
#include "feature_extractor/types.hpp"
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

  virtual void warmup() = 0;

  virtual void extract(const cv::Mat &image, FeatureVector &feature,
                       Timings &timings) const = 0;

  virtual void extract(const std::vector<cv::Mat> &images,
                       std::vector<FeatureVector> &features,
                       Timings &timings) const = 0;

  virtual void extractFromDetections(
      const cv::Mat &frame,
      const std::vector<detectiondata::Detection> &detections,
      std::vector<FeatureVector> &features, Timings &timings) const = 0;

  [[nodiscard]] virtual auto backendName() const -> std::string = 0;
  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;
  [[nodiscard]] virtual auto inputWidth() const noexcept -> int = 0;
  [[nodiscard]] virtual auto inputHeight() const noexcept -> int = 0;
};

} // namespace feature_extractor
