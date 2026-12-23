#include "feature_extractor/extractor_clip.hpp"

#include "feature_extractor/utils.hpp"

#include <stdexcept>

namespace feature_extractor {

ExtractorClip::ExtractorClip(const FeatureConfig &config)
    : BaseOnnxExtractor(config, BACKEND_NAME, DEFAULT_MEAN, DEFAULT_STD,
                        DEFAULT_SIZE, DEFAULT_SIZE, ResizeMode::CENTER_CROP) {}

auto ExtractorClip::poolOutput(const std::vector<cv::Mat> &outputs,
                               int batch_idx,
                               const detectiondata::Mask &mask) const
    -> std::vector<float> {
  if (outputs.empty()) {
    throw std::runtime_error("ExtractorClip: model produced no outputs");
  }
  return poolSequenceTokens(outputs.front(), batch_idx, poolingMode(), 1, 0, 0,
                            mask);
}

} // namespace feature_extractor
