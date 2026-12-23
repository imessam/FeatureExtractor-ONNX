#pragma once

#include "base_config.h"
#include "feature_extractor/types.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

#define FE_STR(x) #x
#define FE_XSTR(x) FE_STR(x)

namespace feature_extractor {

/**
 * @struct FeatureConfig
 * @brief Structured YAML/environment configuration for feature extractors.
 */
struct FeatureConfig : public BaseConfig {
private:
  static constexpr const char *KEY_MODEL_PATH = "model_path";
  static constexpr const char *KEY_DEVICE = "device";
  static constexpr const char *KEY_PROVIDER = "provider";
  static constexpr const char *KEY_TRT_CACHE_PATH = "trt_cache_path";
  static constexpr const char *KEY_INPUT_WIDTH = "input_width";
  static constexpr const char *KEY_INPUT_HEIGHT = "input_height";
  static constexpr const char *KEY_MAX_BATCH_SIZE = "max_batch_size";
  static constexpr const char *KEY_OPT_BATCH_SIZE = "opt_batch_size";
  static constexpr const char *KEY_RESIZE_MODE = "resize_mode";
  static constexpr const char *KEY_POOLING = "pooling";
  static constexpr const char *KEY_L2_NORMALIZE = "l2_normalize";
  static constexpr const char *KEY_MIN_BOX_SIZE = "min_box_size";
  static constexpr const char *KEY_CROP_PADDING = "crop_padding";
  static constexpr const char *KEY_MEAN = "mean";
  static constexpr const char *KEY_STD = "std";

  static constexpr const char *DEFAULT_DEVICE = "gpu";
  static constexpr const char *DEFAULT_PROVIDER = "auto";
  static constexpr int DEFAULT_INPUT_SIZE = 0;
  static constexpr int DEFAULT_MAX_BATCH_SIZE = 32;
  static constexpr int DEFAULT_OPT_BATCH_SIZE = 16;
  static constexpr const char *DEFAULT_RESIZE_MODE = "letterbox";
  static constexpr const char *DEFAULT_POOLING = "none";
  static constexpr const char *DEFAULT_L2_NORMALIZE = "true";
  static constexpr int DEFAULT_MIN_BOX_SIZE = 16;
  static constexpr float DEFAULT_CROP_PADDING = 0.0F;
  static constexpr size_t NUM_COLOR_CHANNELS = 3U;

public:
  enum class BACKEND : std::uint8_t { DINOV2, OSNET, CLIP, GENERIC };

  FeatureConfig() {
    this->str_to_enum = {
        {"dinov2", static_cast<int>(BACKEND::DINOV2)},
        {"osnet", static_cast<int>(BACKEND::OSNET)},
        {"clip", static_cast<int>(BACKEND::CLIP)},
        {"generic", static_cast<int>(BACKEND::GENERIC)}};
    this->enum_to_str = {
        {static_cast<int>(BACKEND::DINOV2), "dinov2"},
        {static_cast<int>(BACKEND::OSNET), "osnet"},
        {static_cast<int>(BACKEND::CLIP), "clip"},
        {static_cast<int>(BACKEND::GENERIC), "generic"}};

    this->backend_env_key = "FEATURE_BACKEND";
    this->default_backend = static_cast<int>(BACKEND::DINOV2);
    this->current_backend = static_cast<int>(BACKEND::DINOV2);

#ifdef SOURCE_ROOT_FEATURE_EXTRACTOR
    std::string root_dir = FE_XSTR(SOURCE_ROOT_FEATURE_EXTRACTOR);
    this->config_dir = root_dir + "/configs";
#else
    this->config_dir = "configs";
#endif

    this->required_keys = {KEY_MODEL_PATH};

    this->params = {
        {KEY_MODEL_PATH, ""},
        {KEY_DEVICE, DEFAULT_DEVICE},
        {KEY_PROVIDER, DEFAULT_PROVIDER},
        {KEY_TRT_CACHE_PATH, ""},
        {KEY_INPUT_WIDTH, std::to_string(DEFAULT_INPUT_SIZE)},
        {KEY_INPUT_HEIGHT, std::to_string(DEFAULT_INPUT_SIZE)},
        {KEY_MAX_BATCH_SIZE, std::to_string(DEFAULT_MAX_BATCH_SIZE)},
        {KEY_OPT_BATCH_SIZE, std::to_string(DEFAULT_OPT_BATCH_SIZE)},
        {KEY_RESIZE_MODE, DEFAULT_RESIZE_MODE},
        {KEY_POOLING, DEFAULT_POOLING},
        {KEY_L2_NORMALIZE, DEFAULT_L2_NORMALIZE},
        {KEY_MIN_BOX_SIZE, std::to_string(DEFAULT_MIN_BOX_SIZE)},
        {KEY_CROP_PADDING, std::to_string(DEFAULT_CROP_PADDING)},
        {KEY_MEAN, ""},
        {KEY_STD, ""},
    };
  }

  [[nodiscard]] auto param(const std::string &key,
                           const std::string &fallback = "") const
      -> std::string {
    auto iter = params.find(key);
    return (iter != params.end()) ? iter->second : fallback;
  }

  [[nodiscard]] auto extraParam(const std::string &key,
                                const std::string &fallback = "") const
      -> std::string {
    auto iter = extra_params.find(key);
    return (iter != extra_params.end()) ? iter->second : fallback;
  }

  [[nodiscard]] auto modelPath() const -> std::string {
    return param(KEY_MODEL_PATH);
  }
  [[nodiscard]] auto device() const -> std::string {
    std::string dev = param(KEY_DEVICE, DEFAULT_DEVICE);
    std::transform(dev.begin(), dev.end(), dev.begin(), [](unsigned char chr) {
      return static_cast<char>(std::tolower(chr));
    });
    return dev;
  }
  [[nodiscard]] auto provider() const -> Provider {
    return providerFromString(param(KEY_PROVIDER, DEFAULT_PROVIDER));
  }
  [[nodiscard]] auto trtCachePath() const -> std::string {
    return param(KEY_TRT_CACHE_PATH);
  }
  [[nodiscard]] auto inputWidth() const -> int {
    return std::stoi(param(KEY_INPUT_WIDTH, std::to_string(DEFAULT_INPUT_SIZE)));
  }
  [[nodiscard]] auto inputHeight() const -> int {
    return std::stoi(
        param(KEY_INPUT_HEIGHT, std::to_string(DEFAULT_INPUT_SIZE)));
  }
  [[nodiscard]] auto maxBatchSize() const -> int {
    return std::stoi(
        param(KEY_MAX_BATCH_SIZE, std::to_string(DEFAULT_MAX_BATCH_SIZE)));
  }
  [[nodiscard]] auto optBatchSize() const -> int {
    return std::stoi(
        param(KEY_OPT_BATCH_SIZE, std::to_string(DEFAULT_OPT_BATCH_SIZE)));
  }
  [[nodiscard]] auto resizeMode() const -> ResizeMode {
    return resizeModeFromString(param(KEY_RESIZE_MODE, DEFAULT_RESIZE_MODE));
  }
  [[nodiscard]] auto poolingMode() const -> PoolingMode {
    return poolingModeFromString(param(KEY_POOLING, DEFAULT_POOLING));
  }
  [[nodiscard]] auto l2Normalize() const -> bool {
    std::string val = param(KEY_L2_NORMALIZE, DEFAULT_L2_NORMALIZE);
    std::transform(val.begin(), val.end(), val.begin(), [](unsigned char chr) {
      return static_cast<char>(std::tolower(chr));
    });
    return val == "true" || val == "1" || val == "yes" || val == "on";
  }
  [[nodiscard]] auto minBoxSize() const -> int {
    return std::stoi(
        param(KEY_MIN_BOX_SIZE, std::to_string(DEFAULT_MIN_BOX_SIZE)));
  }
  [[nodiscard]] auto cropPadding() const -> float {
    return std::stof(
        param(KEY_CROP_PADDING, std::to_string(DEFAULT_CROP_PADDING)));
  }

  [[nodiscard]] auto parseFloat3(const std::string &key,
                                 const std::array<float, 3> &fallback) const
      -> std::array<float, 3> {
    const std::string raw = param(key);
    if (raw.empty()) {
      return fallback;
    }
    return parseCsvFloat3(key, raw);
  }

  void validate() const {
    if (modelPath().empty()) {
      throw std::invalid_argument(
          "FeatureConfig: required field 'model_path' is empty");
    }
    const std::string dev = device();
    if (dev != "gpu" && dev != "cpu") {
      throw std::invalid_argument("FeatureConfig: unsupported device '" + dev +
                                  "'. Expected 'gpu' or 'cpu'.");
    }
    (void)provider();
    (void)resizeMode();
    (void)poolingMode();

    const int width = parseIntField(KEY_INPUT_WIDTH);
    const int height = parseIntField(KEY_INPUT_HEIGHT);
    const int max_batch = parseIntField(KEY_MAX_BATCH_SIZE);
    const int opt_batch = parseIntField(KEY_OPT_BATCH_SIZE);
    const int min_box = parseIntField(KEY_MIN_BOX_SIZE);
    const float padding = parseFloatField(KEY_CROP_PADDING);

    if (width < 0 || height < 0) {
      throw std::invalid_argument(
          "FeatureConfig: 'input_width' and 'input_height' must be >= 0");
    }
    if (max_batch <= 0 || opt_batch <= 0) {
      throw std::invalid_argument(
          "FeatureConfig: 'max_batch_size' and 'opt_batch_size' must be > 0");
    }
    if (min_box < 0) {
      throw std::invalid_argument(
          "FeatureConfig: 'min_box_size' must be >= 0");
    }
    if (padding < 0.0F) {
      throw std::invalid_argument(
          "FeatureConfig: 'crop_padding' must be >= 0.0");
    }

    const std::string mean_str = param(KEY_MEAN);
    if (!mean_str.empty()) {
      (void)parseCsvFloat3(KEY_MEAN, mean_str);
    }
    const std::string std_str = param(KEY_STD);
    if (!std_str.empty()) {
      const auto parsed = parseCsvFloat3(KEY_STD, std_str);
      for (float val : parsed) {
        if (val <= 0.0F) {
          throw std::invalid_argument(
              "FeatureConfig: all 'std' values must be > 0");
        }
      }
    }
  }

private:
  [[nodiscard]] auto parseIntField(const std::string &key) const -> int {
    try {
      return std::stoi(param(key));
    } catch (const std::exception &) {
      throw std::invalid_argument("FeatureConfig: invalid integer '" + key +
                                  "'");
    }
  }

  [[nodiscard]] auto parseFloatField(const std::string &key) const -> float {
    try {
      return std::stof(param(key));
    } catch (const std::exception &) {
      throw std::invalid_argument("FeatureConfig: invalid numeric '" + key +
                                  "'");
    }
  }

  [[nodiscard]] static auto parseCsvFloat3(const std::string &key,
                                           const std::string &raw)
      -> std::array<float, NUM_COLOR_CHANNELS> {
    std::string cleaned = raw;
    cleaned.erase(std::remove_if(cleaned.begin(), cleaned.end(),
                                 [](unsigned char chr) {
                                   return chr == '[' || chr == ']' ||
                                          std::isspace(chr) != 0;
                                 }),
                  cleaned.end());
    std::array<float, NUM_COLOR_CHANNELS> result{};
    std::stringstream stream(cleaned);
    std::string token;
    size_t count = 0U;
    while (std::getline(stream, token, ',')) {
      if (token.empty()) {
        continue;
      }
      if (count >= NUM_COLOR_CHANNELS) {
        throw std::invalid_argument("FeatureConfig: '" + key +
                                    "' must have exactly 3 comma-separated floats");
      }
      try {
        result.at(count) = std::stof(token);
      } catch (const std::exception &) {
        throw std::invalid_argument("FeatureConfig: invalid float in '" + key +
                                    "'");
      }
      ++count;
    }
    if (count != NUM_COLOR_CHANNELS) {
      throw std::invalid_argument("FeatureConfig: '" + key +
                                  "' must have exactly 3 comma-separated floats");
    }
    return result;
  }
};

} // namespace feature_extractor
