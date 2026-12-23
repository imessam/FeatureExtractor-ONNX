#pragma once

#include "feature_extractor/base_onnx_extractor.hpp"
#include <array>
#include <vector>

namespace feature_extractor {

/**
 * @brief Generic YAML-driven feature extractor for timm/torchvision backbones
 * (MobileNetV3, ConvNeXt, ResNet, etc.).
 */
class ExtractorGeneric : public BaseOnnxExtractor {
public:
  explicit ExtractorGeneric(const FeatureConfig &config);

protected:
  [[nodiscard]] auto poolOutput(const std::vector<cv::Mat> &outputs,
                                int batch_idx,
                                const detectiondata::Mask &mask) const
      -> std::vector<float> override;

private:
  static constexpr const char *BACKEND_NAME = "generic";
  static constexpr std::array<float, 3> DEFAULT_MEAN{0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> DEFAULT_STD{0.229F, 0.224F, 0.225F};
  static constexpr int DEFAULT_SIZE = 224;
};

} // namespace feature_extractor
