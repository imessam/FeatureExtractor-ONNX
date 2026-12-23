#pragma once

#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/ifeature_extractor.hpp"
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace feature_extractor {

/**
 * @brief Factory creating IFeatureExtractor instances from config, YAML, or
 * FEATURE_BACKEND environment variable.
 */
class FeatureExtractorFactory {
public:
  using Creator = std::function<std::unique_ptr<IFeatureExtractor>(
      const FeatureConfig &)>;

  static void registerBackend(std::string_view name, Creator creator);

  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;

  [[nodiscard]] static auto create(const FeatureConfig &config)
      -> std::unique_ptr<IFeatureExtractor>;

  [[nodiscard]] static auto
  createFromYaml(const std::string &yaml_path,
                 const std::string &backend_override = "")
      -> std::unique_ptr<IFeatureExtractor>;

  [[nodiscard]] static auto
  createFromEnv(const std::string &backend_override = "")
      -> std::unique_ptr<IFeatureExtractor>;
};

} // namespace feature_extractor
