#pragma once

#include "feature_extractor/base_onnx_extractor.hpp"
#include <array>
#include <expected>
#include <memory>
#include <vector>

namespace feature_extractor {

/**
 * @brief Feature extractor for CLIP, SigLIP, and MobileCLIP vision encoders.
 *
 * Uses CLIP normalization by default (overridable via YAML for SigLIP).
 */
class ExtractorClip : public BaseOnnxExtractor {
private:
  struct PrivateTag {};

public:
  explicit ExtractorClip(PrivateTag /*tag*/);

  [[nodiscard]] static auto create(const FeatureConfig &config)
      -> std::expected<std::unique_ptr<ExtractorClip>, FeatureError>;

protected:
  [[nodiscard]] auto poolOutput(const std::vector<cv::Mat> &outputs,
                                int batch_idx,
                                const detectiondata::Mask &mask) const
      -> std::expected<std::vector<float>, FeatureError> override;

private:
  static constexpr const char *BACKEND_NAME = "clip";
  static constexpr const char *LOG_TAG = "ExtractorClip";
  static constexpr std::array<float, 3> DEFAULT_MEAN{0.48145466F, 0.4578275F,
                                                     0.40821073F};
  static constexpr std::array<float, 3> DEFAULT_STD{0.26862954F, 0.26130258F,
                                                    0.27577711F};
  static constexpr int DEFAULT_SIZE = 224;
};

} // namespace feature_extractor
