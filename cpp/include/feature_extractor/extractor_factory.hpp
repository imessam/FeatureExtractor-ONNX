#pragma once

#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/ifeature_extractor.hpp"
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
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
  using Creator = std::function<std::expected<
      std::unique_ptr<IFeatureExtractor>, FeatureError>(const FeatureConfig &)>;

  [[nodiscard]] static auto registerBackend(std::string_view name,
                                            Creator creator)
      -> std::expected<void, FeatureError>;

  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;

  [[nodiscard]] static auto create(const FeatureConfig &config)
      -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError>;

  [[nodiscard]] static auto createFromYaml(std::string_view yaml_path,
                                           std::string_view backend_override =
                                               "")
      -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError>;

  [[nodiscard]] static auto createFromEnv(std::string_view backend_override =
                                              "")
      -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError>;

private:
  struct RegistryState {
    std::mutex mtx;
    std::map<std::string, Creator> creators;
    bool builtins_registered{false};

    void ensureBuiltinsRegisteredLocked();
  };

  [[nodiscard]] static auto registry() -> RegistryState &;
  [[nodiscard]] static auto buildBuiltins() -> std::map<std::string, Creator>;
  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;

  static constexpr const char *LOG_TAG = "FeatureExtractorFactory";
  static constexpr const char *BACKEND_DINOV2 = "dinov2";
  static constexpr const char *BACKEND_OSNET = "osnet";
  static constexpr const char *BACKEND_CLIP = "clip";
  static constexpr const char *BACKEND_GENERIC = "generic";
  static constexpr int NO_EXPLICIT_BACKEND = -1;
};

} // namespace feature_extractor
