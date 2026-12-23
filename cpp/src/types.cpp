#include "feature_extractor/types.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace feature_extractor {

namespace {

auto toLower(std::string_view input) -> std::string {
  std::string out(input);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char chr) {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

} // namespace

auto providerFromString(std::string_view provider) -> Provider {
  const std::string lower = toLower(provider);
  if (lower == "auto" || lower.empty()) {
    return Provider::AUTO;
  }
  if (lower == "tensorrt" || lower == "trt") {
    return Provider::TensorRT;
  }
  if (lower == "cuda" || lower == "gpu") {
    return Provider::CUDA;
  }
  if (lower == "cpu") {
    return Provider::CPU;
  }
  throw std::invalid_argument("Unsupported provider '" + std::string(provider) +
                              "'. Expected auto, tensorrt, cuda, or cpu.");
}

auto providerToString(Provider provider) -> std::string_view {
  switch (provider) {
  case Provider::AUTO:
    return "auto";
  case Provider::TensorRT:
    return "tensorrt";
  case Provider::CUDA:
    return "cuda";
  case Provider::CPU:
    return "cpu";
  }
  return "auto";
}

auto resizeModeFromString(std::string_view mode) -> ResizeMode {
  const std::string lower = toLower(mode);
  if (lower == "stretch") {
    return ResizeMode::STRETCH;
  }
  if (lower == "letterbox" || lower.empty()) {
    return ResizeMode::LETTERBOX;
  }
  if (lower == "center_crop" || lower == "centercrop") {
    return ResizeMode::CENTER_CROP;
  }
  throw std::invalid_argument("Unsupported resize_mode '" + std::string(mode) +
                              "'. Expected stretch, letterbox, or center_crop.");
}

auto resizeModeToString(ResizeMode mode) -> std::string_view {
  switch (mode) {
  case ResizeMode::STRETCH:
    return "stretch";
  case ResizeMode::LETTERBOX:
    return "letterbox";
  case ResizeMode::CENTER_CROP:
    return "center_crop";
  }
  return "letterbox";
}

auto poolingModeFromString(std::string_view mode) -> PoolingMode {
  const std::string lower = toLower(mode);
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
  throw std::invalid_argument(
      "Unsupported pooling mode '" + std::string(mode) +
      "'. Expected none, cls, mean, mask_mean, or cls_and_mean.");
}

auto poolingModeToString(PoolingMode mode) -> std::string_view {
  switch (mode) {
  case PoolingMode::NONE:
    return "none";
  case PoolingMode::CLS:
    return "cls";
  case PoolingMode::MEAN:
    return "mean";
  case PoolingMode::MASK_MEAN:
    return "mask_mean";
  case PoolingMode::CLS_AND_MEAN:
    return "cls_and_mean";
  }
  return "none";
}

} // namespace feature_extractor
