#pragma once

#include "feature_extractor/base_onnx_extractor.hpp"
#include <array>
#include <expected>
#include <memory>
#include <vector>

namespace feature_extractor {

/**
 * @brief Feature extractor for DINOv2 and DINOv2-register ViT models.
 *
 * Supports 2D CLS outputs [B, D] as well as 3D token sequences [B, T, D]
 * with CLS, MEAN, CLS_AND_MEAN, and MASK_MEAN patch pooling.
 */
class ExtractorDinov2 : public BaseOnnxExtractor {
private:
  struct PrivateTag {};

public:
  explicit ExtractorDinov2(PrivateTag /*tag*/);

  [[nodiscard]] static auto create(const FeatureConfig &config)
      -> std::expected<std::unique_ptr<ExtractorDinov2>, FeatureError>;

protected:
  [[nodiscard]] auto poolOutput(const std::vector<cv::Mat> &outputs,
                                int batch_idx,
                                const detectiondata::Mask &mask) const
      -> std::expected<std::vector<float>, FeatureError> override;

private:
  int patch_size_{DEFAULT_PATCH_SIZE};
  int num_prefix_tokens_{DEFAULT_PREFIX_TOKENS};
  int grid_h_{0};
  int grid_w_{0};

  static constexpr const char *BACKEND_NAME = "dinov2";
  static constexpr const char *LOG_TAG = "ExtractorDinov2";
  static constexpr const char *KEY_PATCH_SIZE = "patch_size";
  static constexpr const char *KEY_NUM_PREFIX_TOKENS = "num_prefix_tokens";
  static constexpr std::array<float, 3> DEFAULT_MEAN{0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> DEFAULT_STD{0.229F, 0.224F, 0.225F};
  static constexpr int DEFAULT_SIZE = 224;
  static constexpr int DEFAULT_PATCH_SIZE = 14;
  static constexpr int DEFAULT_PREFIX_TOKENS = 1;
};

} // namespace feature_extractor
