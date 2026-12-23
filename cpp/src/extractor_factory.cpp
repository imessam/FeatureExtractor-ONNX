#include "feature_extractor/extractor_factory.hpp"

#include "config_loader.h"
#include "feature_extractor/extractor_clip.hpp"
#include "feature_extractor/extractor_dinov2.hpp"
#include "feature_extractor/extractor_generic.hpp"
#include "feature_extractor/extractor_osnet.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace feature_extractor {

namespace {

class FactoryDetail {
public:
  static constexpr auto noExplicitBackend() noexcept -> int {
    return NO_EXPLICIT_BACKEND;
  }

  template <typename MapType> static void registerBuiltins(MapType &creators) {
    creators.emplace(BACKEND_DINOV2,
                     [](const FeatureConfig &cfg)
                         -> std::unique_ptr<IFeatureExtractor> {
                       return std::make_unique<ExtractorDinov2>(cfg);
                     });
    creators.emplace(BACKEND_OSNET,
                     [](const FeatureConfig &cfg)
                         -> std::unique_ptr<IFeatureExtractor> {
                       return std::make_unique<ExtractorOsnet>(cfg);
                     });
    creators.emplace(BACKEND_CLIP,
                     [](const FeatureConfig &cfg)
                         -> std::unique_ptr<IFeatureExtractor> {
                       return std::make_unique<ExtractorClip>(cfg);
                     });
    creators.emplace(BACKEND_GENERIC,
                     [](const FeatureConfig &cfg)
                         -> std::unique_ptr<IFeatureExtractor> {
                       return std::make_unique<ExtractorGeneric>(cfg);
                     });
  }

private:
  static constexpr const char *BACKEND_DINOV2 = "dinov2";
  static constexpr const char *BACKEND_OSNET = "osnet";
  static constexpr const char *BACKEND_CLIP = "clip";
  static constexpr const char *BACKEND_GENERIC = "generic";
  static constexpr int NO_EXPLICIT_BACKEND = -1;
};

struct RegistryState {
  std::mutex mtx;
  std::map<std::string, FeatureExtractorFactory::Creator> creators;
  bool builtins_registered{false};
};

auto toLower(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto registry() -> RegistryState & {
  static RegistryState state;
  return state;
}

void ensureBuiltinsRegisteredLocked(RegistryState &state) {
  if (state.builtins_registered) {
    return;
  }
  FactoryDetail::registerBuiltins(state.creators);
  state.builtins_registered = true;
}

} // namespace

void FeatureExtractorFactory::registerBackend(std::string_view name,
                                              Creator creator) {
  const std::string key = toLower(name);
  if (key.empty() || !creator) {
    throw std::invalid_argument(
        "FeatureExtractorFactory::registerBackend: invalid name or creator");
  }
  auto &state = registry();
  std::lock_guard<std::mutex> lock(state.mtx);
  ensureBuiltinsRegisteredLocked(state);
  state.creators[key] = std::move(creator);
}

auto FeatureExtractorFactory::registeredBackends() -> std::vector<std::string> {
  auto &state = registry();
  std::lock_guard<std::mutex> lock(state.mtx);
  ensureBuiltinsRegisteredLocked(state);
  std::vector<std::string> names;
  names.reserve(state.creators.size());
  for (const auto &entry : state.creators) {
    names.push_back(entry.first);
  }
  return names;
}

auto FeatureExtractorFactory::create(const FeatureConfig &config)
    -> std::unique_ptr<IFeatureExtractor> {
  config.validate();
  const std::string backend = toLower(config.getBackendName());

  Creator creator;
  {
    auto &state = registry();
    std::lock_guard<std::mutex> lock(state.mtx);
    ensureBuiltinsRegisteredLocked(state);
    auto iter = state.creators.find(backend);
    if (iter == state.creators.end()) {
      throw std::invalid_argument(
          "FeatureExtractorFactory::create: unknown backend '" + backend + "'");
    }
    creator = iter->second;
  }
  return creator(config);
}

auto FeatureExtractorFactory::createFromYaml(
    const std::string &yaml_path, const std::string &backend_override)
    -> std::unique_ptr<IFeatureExtractor> {
  FeatureConfig config;
  ConfigLoader::loadFromYamlFile(config, yaml_path);

  if (!backend_override.empty()) {
    const std::string lower_override = toLower(backend_override);
    if (config.str_to_enum.find(lower_override) == config.str_to_enum.end()) {
      throw std::invalid_argument(
          "FeatureExtractorFactory::createFromYaml: unknown backend override '" +
          backend_override + "'");
    }
    config.setBackend(lower_override);
  } else {
    const std::string extracted =
        toLower(ConfigLoader::extractBackendFromFileName(yaml_path));
    if (!extracted.empty() &&
        config.str_to_enum.find(extracted) != config.str_to_enum.end()) {
      config.setBackend(extracted);
    }
  }
  return create(config);
}

auto FeatureExtractorFactory::createFromEnv(
    const std::string &backend_override)
    -> std::unique_ptr<IFeatureExtractor> {
  FeatureConfig config;
  int explicit_id = FactoryDetail::noExplicitBackend();
  if (!backend_override.empty()) {
    const std::string lower_override = toLower(backend_override);
    auto iter = config.str_to_enum.find(lower_override);
    if (iter == config.str_to_enum.end()) {
      throw std::invalid_argument(
          "FeatureExtractorFactory::createFromEnv: unknown backend '" +
          backend_override + "'");
    }
    explicit_id = iter->second;
  }
  ConfigLoader::load(config, explicit_id);
  return create(config);
}

} // namespace feature_extractor
