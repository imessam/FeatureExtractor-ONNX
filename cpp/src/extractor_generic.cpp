#include "feature_extractor/extractor_generic.hpp"

#include "feature_extractor/utils.hpp"

#include <stdexcept>

namespace feature_extractor {

ExtractorGeneric::ExtractorGeneric(const FeatureConfig &config)
    : BaseOnnxExtractor(config, BACKEND_NAME, DEFAULT_MEAN, DEFAULT_STD,
                        DEFAULT_SIZE, DEFAULT_SIZE, ResizeMode::LETTERBOX) {}

auto ExtractorGeneric::poolOutput(const std::vector<cv::Mat> &outputs,
                                  int batch_idx,
                                  const detectiondata::Mask &mask) const
    -> std::vector<float> {
  if (outputs.empty()) {
    throw std::runtime_error("ExtractorGeneric: model produced no outputs");
  }
  return poolSequenceTokens(outputs.front(), batch_idx, poolingMode(), 0, 0, 0,
                            mask);
}

} // namespace feature_extractor
