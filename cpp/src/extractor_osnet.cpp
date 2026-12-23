#include "feature_extractor/extractor_osnet.hpp"

#include "feature_extractor/utils.hpp"

#include <stdexcept>

namespace feature_extractor {

ExtractorOsnet::ExtractorOsnet(const FeatureConfig &config)
    : BaseOnnxExtractor(config, BACKEND_NAME, DEFAULT_MEAN, DEFAULT_STD,
                        DEFAULT_HEIGHT, DEFAULT_WIDTH, ResizeMode::STRETCH) {}

auto ExtractorOsnet::poolOutput(const std::vector<cv::Mat> &outputs,
                                int batch_idx,
                                const detectiondata::Mask &mask) const
    -> std::vector<float> {
  if (outputs.empty()) {
    throw std::runtime_error("ExtractorOsnet: model produced no outputs");
  }
  return poolSequenceTokens(outputs.front(), batch_idx, poolingMode(), 0, 0, 0,
                            mask);
}

} // namespace feature_extractor
