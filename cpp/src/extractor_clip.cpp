#include "feature_extractor/extractor_clip.hpp"

#include "feature_extractor/utils.hpp"

#include <logger.h>

namespace feature_extractor {

ExtractorClip::ExtractorClip(PrivateTag /*tag*/)
    : BaseOnnxExtractor(BACKEND_NAME) {}

auto ExtractorClip::create(const FeatureConfig &config)
    -> std::expected<std::unique_ptr<ExtractorClip>, FeatureError> {
  auto instance = std::make_unique<ExtractorClip>(PrivateTag{});
  if (const auto init_res = instance->initializeBase(
          config, DEFAULT_MEAN, DEFAULT_STD, DEFAULT_SIZE, DEFAULT_SIZE,
          ResizeMode::CENTER_CROP);
      !init_res) {
    return std::unexpected(init_res.error());
  }
  return instance;
}

auto ExtractorClip::poolOutput(const std::vector<cv::Mat> &outputs,
                               int batch_idx,
                               const detectiondata::Mask &mask) const
    -> std::expected<std::vector<float>, FeatureError> {
  if (outputs.empty()) {
    logger::err(LOG_TAG) << "Model produced no outputs";
    return std::unexpected(FeatureError::EmptyModelOutput);
  }
  return FeatureUtils::poolSequenceTokens(outputs.front(), batch_idx,
                                          poolingMode(), 1, 0, 0, mask);
}

} // namespace feature_extractor
