#include "feature_extractor/types.hpp"

#include <algorithm>
#include <cctype>
#include <logger.h>
#include <string>

namespace feature_extractor {

auto FeatureTypeUtils::toLowerAscii(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto FeatureTypeUtils::resizeModeFromString(std::string_view mode)
    -> std::expected<ResizeMode, FeatureError> {
  const std::string lower = toLowerAscii(mode);
  if (lower == "stretch") {
    return ResizeMode::STRETCH;
  }
  if (lower == "letterbox" || lower.empty()) {
    return ResizeMode::LETTERBOX;
  }
  if (lower == "center_crop" || lower == "centercrop") {
    return ResizeMode::CENTER_CROP;
  }
  logger::err("FeatureTypeUtils")
      << "Unsupported resize_mode '" << mode
      << "'. Expected stretch, letterbox, or center_crop.";
  return std::unexpected(FeatureError::InvalidResizeMode);
}

auto FeatureTypeUtils::poolingModeFromString(std::string_view mode)
    -> std::expected<PoolingMode, FeatureError> {
  const std::string lower = toLowerAscii(mode);
  if (lower == "none" || lower.empty()) {
    return PoolingMode::NONE;
  }
  if (lower == "cls") {
    return PoolingMode::CLS;
  }
  if (lower == "mean") {
    return PoolingMode::MEAN;
  }
  if (lower == "mask_mean" || lower == "maskmean") {
    return PoolingMode::MASK_MEAN;
  }
  if (lower == "cls_and_mean" || lower == "cls+mean") {
    return PoolingMode::CLS_AND_MEAN;
  }
  logger::err("FeatureTypeUtils")
      << "Unsupported pooling mode '" << mode
      << "'. Expected none, cls, mean, mask_mean, or cls_and_mean.";
  return std::unexpected(FeatureError::InvalidPoolingMode);
}

} // namespace feature_extractor
