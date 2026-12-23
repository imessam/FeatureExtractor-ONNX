#include "feature_extractor/extractor_dinov2.hpp"

#include "feature_extractor/utils.hpp"

#include <stdexcept>
#include <string>

namespace feature_extractor {

ExtractorDinov2::ExtractorDinov2(const FeatureConfig &config)
    : BaseOnnxExtractor(config, BACKEND_NAME, DEFAULT_MEAN, DEFAULT_STD,
                        DEFAULT_SIZE, DEFAULT_SIZE, ResizeMode::LETTERBOX) {
  const std::string patch_str = config.extraParam(KEY_PATCH_SIZE);
  if (!patch_str.empty()) {
    patch_size_ = std::stoi(patch_str);
  }
  const std::string prefix_str = config.extraParam(KEY_NUM_PREFIX_TOKENS);
  if (!prefix_str.empty()) {
    num_prefix_tokens_ = std::stoi(prefix_str);
  }

  if (patch_size_ <= 0) {
    throw std::invalid_argument(
        "ExtractorDinov2: 'patch_size' must be > 0");
  }
  if (num_prefix_tokens_ < 0) {
    throw std::invalid_argument(
        "ExtractorDinov2: 'num_prefix_tokens' must be >= 0");
  }

  const PoolingMode mode = poolingMode();
  const bool needs_grid =
      (mode == PoolingMode::MEAN || mode == PoolingMode::MASK_MEAN ||
       mode == PoolingMode::CLS_AND_MEAN);
  if (needs_grid && (inputHeight() % patch_size_ != 0 ||
                     inputWidth() % patch_size_ != 0)) {
    throw std::invalid_argument(
        "ExtractorDinov2: input height and width must be divisible by "
        "patch_size for spatial token pooling");
  }

  grid_h_ = inputHeight() / patch_size_;
  grid_w_ = inputWidth() / patch_size_;
}

auto ExtractorDinov2::poolOutput(const std::vector<cv::Mat> &outputs,
                                 int batch_idx,
                                 const detectiondata::Mask &mask) const
    -> std::vector<float> {
  if (outputs.empty()) {
    throw std::runtime_error("ExtractorDinov2: model produced no outputs");
  }
  return poolSequenceTokens(outputs.front(), batch_idx, poolingMode(),
                            num_prefix_tokens_, grid_h_, grid_w_, mask);
}

} // namespace feature_extractor
