#include "feature_extractor/extractor_dinov2.hpp"

#include "feature_extractor/utils.hpp"

#include <logger.h>
#include <string>

namespace feature_extractor {

ExtractorDinov2::ExtractorDinov2(PrivateTag /*tag*/)
    : BaseOnnxExtractor(BACKEND_NAME) {}

auto ExtractorDinov2::create(const FeatureConfig &config)
    -> std::expected<std::unique_ptr<ExtractorDinov2>, FeatureError> {
  auto instance = std::make_unique<ExtractorDinov2>(PrivateTag{});
  if (const auto init_res = instance->initializeBase(
          config, DEFAULT_MEAN, DEFAULT_STD, DEFAULT_SIZE, DEFAULT_SIZE,
          ResizeMode::LETTERBOX);
      !init_res) {
    return std::unexpected(init_res.error());
  }

  const std::string patch_str = config.extraParam(KEY_PATCH_SIZE);
  if (!patch_str.empty()) {
    const auto parsed = FeatureConfig::parseIntValue(KEY_PATCH_SIZE, patch_str);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    instance->patch_size_ = *parsed;
  }
  const std::string prefix_str = config.extraParam(KEY_NUM_PREFIX_TOKENS);
  if (!prefix_str.empty()) {
    const auto parsed =
        FeatureConfig::parseIntValue(KEY_NUM_PREFIX_TOKENS, prefix_str);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    instance->num_prefix_tokens_ = *parsed;
  }

  if (instance->patch_size_ <= 0) {
    logger::err(LOG_TAG) << "'patch_size' must be > 0";
    return std::unexpected(FeatureError::InvalidConfig);
  }
  if (instance->num_prefix_tokens_ < 0) {
    logger::err(LOG_TAG) << "'num_prefix_tokens' must be >= 0";
    return std::unexpected(FeatureError::InvalidConfig);
  }

  const PoolingMode mode = instance->poolingMode();
  const bool needs_grid =
      (mode == PoolingMode::MEAN || mode == PoolingMode::MASK_MEAN ||
       mode == PoolingMode::CLS_AND_MEAN);
  if (needs_grid && (instance->inputHeight() % instance->patch_size_ != 0 ||
                     instance->inputWidth() % instance->patch_size_ != 0)) {
    logger::err(LOG_TAG)
        << "Input height and width must be divisible by patch_size for spatial "
           "token pooling";
    return std::unexpected(FeatureError::InvalidConfig);
  }

  instance->grid_h_ = instance->inputHeight() / instance->patch_size_;
  instance->grid_w_ = instance->inputWidth() / instance->patch_size_;
  return instance;
}

auto ExtractorDinov2::poolOutput(const std::vector<cv::Mat> &outputs,
                                 int batch_idx,
                                 const detectiondata::Mask &mask) const
    -> std::expected<std::vector<float>, FeatureError> {
  if (outputs.empty()) {
    logger::err(LOG_TAG) << "Model produced no outputs";
    return std::unexpected(FeatureError::EmptyModelOutput);
  }
  return FeatureUtils::poolSequenceTokens(outputs.front(), batch_idx,
                                          poolingMode(), num_prefix_tokens_,
                                          grid_h_, grid_w_, mask);
}

} // namespace feature_extractor
