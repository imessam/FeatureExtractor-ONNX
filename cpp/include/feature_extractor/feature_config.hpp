#pragma once

#include "base_config.h"
#include "feature_extractor/types.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <exception>
#include <expected>
#include <logger.h>
#include <sstream>
#include <string>
#include <string_view>

#define FE_STR(x) #x
#define FE_XSTR(x) FE_STR(x)

namespace feature_extractor {

/**
 * @struct FeatureConfig
 * @brief Structured YAML/environment configuration for feature extractors.
 */
struct FeatureConfig : public BaseConfig {
private:
  static constexpr const char *LOG_TAG = "FeatureConfig";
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
    const std::string root_dir = FE_XSTR(SOURCE_ROOT_FEATURE_EXTRACTOR);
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
    std::ranges::transform(dev, dev.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return dev;
  }
  [[nodiscard]] auto provider() const -> std::expected<Provider, FeatureError> {
    const auto parsed =
        OnnxUtils::providerFromString(param(KEY_PROVIDER, DEFAULT_PROVIDER));
    if (!parsed) {
      logger::err(LOG_TAG) << OnnxUtils::errorToString(parsed.error());
      return std::unexpected(FeatureError::InvalidConfig);
    }
    return *parsed;
  }
  [[nodiscard]] auto trtCachePath() const -> std::string {
    return param(KEY_TRT_CACHE_PATH);
  }
  [[nodiscard]] auto inputWidth() const -> std::expected<int, FeatureError> {
    return parseIntField(KEY_INPUT_WIDTH);
  }
  [[nodiscard]] auto inputHeight() const -> std::expected<int, FeatureError> {
    return parseIntField(KEY_INPUT_HEIGHT);
  }
  [[nodiscard]] auto maxBatchSize() const -> std::expected<int, FeatureError> {
    return parseIntField(KEY_MAX_BATCH_SIZE);
  }
  [[nodiscard]] auto optBatchSize() const -> std::expected<int, FeatureError> {
    return parseIntField(KEY_OPT_BATCH_SIZE);
  }
  [[nodiscard]] auto resizeMode() const
      -> std::expected<ResizeMode, FeatureError> {
    return FeatureTypeUtils::resizeModeFromString(
        param(KEY_RESIZE_MODE, DEFAULT_RESIZE_MODE));
  }
  [[nodiscard]] auto poolingMode() const
      -> std::expected<PoolingMode, FeatureError> {
    return FeatureTypeUtils::poolingModeFromString(
        param(KEY_POOLING, DEFAULT_POOLING));
  }
  [[nodiscard]] auto l2Normalize() const -> bool {
    std::string val = param(KEY_L2_NORMALIZE, DEFAULT_L2_NORMALIZE);
    std::ranges::transform(val, val.begin(), [](unsigned char chr) -> char {
      return static_cast<char>(std::tolower(chr));
    });
    return val == "true" || val == "1" || val == "yes" || val == "on";
  }
  [[nodiscard]] auto minBoxSize() const -> std::expected<int, FeatureError> {
    return parseIntField(KEY_MIN_BOX_SIZE);
  }
  [[nodiscard]] auto cropPadding() const -> std::expected<float, FeatureError> {
    return parseFloatField(KEY_CROP_PADDING);
  }

  [[nodiscard]] auto
  parseFloat3(const std::string &key,
              const std::array<float, NUM_COLOR_CHANNELS> &fallback) const
      -> std::expected<std::array<float, NUM_COLOR_CHANNELS>, FeatureError> {
    const std::string raw = param(key);
    if (raw.empty()) {
      return fallback;
    }
    return parseCsvFloat3(key, raw);
  }

  [[nodiscard]] auto validate() const -> std::expected<void, FeatureError> {
    if (modelPath().empty()) {
      logger::err(LOG_TAG) << "Required field 'model_path' is empty";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    const std::string dev = device();
    if (dev != "gpu" && dev != "cpu") {
      logger::err(LOG_TAG) << "Unsupported device '" << dev
                           << "'. Expected 'gpu' or 'cpu'.";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    if (!provider()) {
      return std::unexpected(FeatureError::InvalidConfig);
    }
    if (const auto res = resizeMode(); !res) {
      return std::unexpected(res.error());
    }
    if (const auto pool = poolingMode(); !pool) {
      return std::unexpected(pool.error());
    }

    const auto width = parseIntField(KEY_INPUT_WIDTH);
    const auto height = parseIntField(KEY_INPUT_HEIGHT);
    const auto max_batch = parseIntField(KEY_MAX_BATCH_SIZE);
    const auto opt_batch = parseIntField(KEY_OPT_BATCH_SIZE);
    const auto min_box = parseIntField(KEY_MIN_BOX_SIZE);
    const auto padding = parseFloatField(KEY_CROP_PADDING);
    if (!width || !height || !max_batch || !opt_batch || !min_box || !padding) {
      return std::unexpected(FeatureError::InvalidConfig);
    }

    if (*width < 0 || *height < 0) {
      logger::err(LOG_TAG)
          << "'input_width' and 'input_height' must be >= 0";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    if (*max_batch <= 0 || *opt_batch <= 0) {
      logger::err(LOG_TAG)
          << "'max_batch_size' and 'opt_batch_size' must be > 0";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    if (*min_box < 0) {
      logger::err(LOG_TAG) << "'min_box_size' must be >= 0";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    if (*padding < 0.0F) {
      logger::err(LOG_TAG) << "'crop_padding' must be >= 0.0";
      return std::unexpected(FeatureError::InvalidConfig);
    }

    const std::string mean_str = param(KEY_MEAN);
    if (!mean_str.empty()) {
      if (const auto parsed = parseCsvFloat3(KEY_MEAN, mean_str); !parsed) {
        return std::unexpected(parsed.error());
      }
    }
    const std::string std_str = param(KEY_STD);
    if (!std_str.empty()) {
      const auto parsed = parseCsvFloat3(KEY_STD, std_str);
      if (!parsed) {
        return std::unexpected(parsed.error());
      }
      for (float val : *parsed) {
        if (val <= 0.0F) {
          logger::err(LOG_TAG) << "All 'std' values must be > 0";
          return std::unexpected(FeatureError::InvalidConfig);
        }
      }
    }
    return {};
  }

  [[nodiscard]] static auto parseIntValue(std::string_view key,
                                          std::string_view raw)
      -> std::expected<int, FeatureError> {
    try {
      size_t consumed = 0U;
      const std::string str(raw);
      const int value = std::stoi(str, &consumed);
      if (consumed != str.size()) {
        logger::err(LOG_TAG) << "Invalid integer '" << key << "': " << raw;
        return std::unexpected(FeatureError::InvalidConfig);
      }
      return value;
    } catch (const std::exception &) {
      logger::err(LOG_TAG) << "Invalid integer '" << key << "': " << raw;
      return std::unexpected(FeatureError::InvalidConfig);
    }
  }

  [[nodiscard]] static auto parseFloatValue(std::string_view key,
                                            std::string_view raw)
      -> std::expected<float, FeatureError> {
    try {
      size_t consumed = 0U;
      const std::string str(raw);
      const float value = std::stof(str, &consumed);
      if (consumed != str.size()) {
        logger::err(LOG_TAG) << "Invalid numeric '" << key << "': " << raw;
        return std::unexpected(FeatureError::InvalidConfig);
      }
      return value;
    } catch (const std::exception &) {
      logger::err(LOG_TAG) << "Invalid numeric '" << key << "': " << raw;
      return std::unexpected(FeatureError::InvalidConfig);
    }
  }

private:
  [[nodiscard]] auto parseIntField(const std::string &key) const
      -> std::expected<int, FeatureError> {
    return parseIntValue(key, param(key));
  }

  [[nodiscard]] auto parseFloatField(const std::string &key) const
      -> std::expected<float, FeatureError> {
    return parseFloatValue(key, param(key));
  }

  [[nodiscard]] static auto parseCsvFloat3(std::string_view key,
                                           const std::string &raw)
      -> std::expected<std::array<float, NUM_COLOR_CHANNELS>, FeatureError> {
    std::string cleaned = raw;
    std::erase_if(cleaned, [](unsigned char chr) -> bool {
      return chr == '[' || chr == ']' || std::isspace(chr) != 0;
    });
    std::array<float, NUM_COLOR_CHANNELS> result{};
    std::stringstream stream(cleaned);
    std::string token;
    size_t count = 0U;
    while (std::getline(stream, token, ',')) {
      if (token.empty()) {
        continue;
      }
      if (count >= NUM_COLOR_CHANNELS) {
        logger::err(LOG_TAG)
            << "'" << key << "' must have exactly 3 comma-separated floats";
        return std::unexpected(FeatureError::InvalidConfig);
      }
      const auto parsed = parseFloatValue(key, token);
      if (!parsed) {
        return std::unexpected(parsed.error());
      }
      result.at(count) = *parsed;
      ++count;
    }
    if (count != NUM_COLOR_CHANNELS) {
      logger::err(LOG_TAG)
          << "'" << key << "' must have exactly 3 comma-separated floats";
      return std::unexpected(FeatureError::InvalidConfig);
    }
    return result;
  }
};

} // namespace feature_extractor
