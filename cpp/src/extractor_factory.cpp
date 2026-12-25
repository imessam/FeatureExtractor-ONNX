#include "feature_extractor/extractor_factory.hpp"

#include "config_loader.h"
#include "feature_extractor/extractor_clip.hpp"
#include "feature_extractor/extractor_dinov2.hpp"
#include "feature_extractor/extractor_generic.hpp"
#include "feature_extractor/extractor_osnet.hpp"

#include <algorithm>
#include <cctype>
#include <logger.h>
#include <string>
#include <utility>

namespace feature_extractor {

auto FeatureExtractorFactory::toLowerAscii(std::string_view input)
    -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto FeatureExtractorFactory::buildBuiltins()
    -> std::map<std::string, Creator> {
  std::map<std::string, Creator> creators;
  creators.emplace(
      BACKEND_DINOV2,
      [](const FeatureConfig &cfg)
          -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
        auto created = ExtractorDinov2::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<IFeatureExtractor>(std::move(*created));
      });
  creators.emplace(
      BACKEND_OSNET,
      [](const FeatureConfig &cfg)
          -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
        auto created = ExtractorOsnet::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<IFeatureExtractor>(std::move(*created));
      });
  creators.emplace(
      BACKEND_CLIP,
      [](const FeatureConfig &cfg)
          -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
        auto created = ExtractorClip::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<IFeatureExtractor>(std::move(*created));
      });
  creators.emplace(
      BACKEND_GENERIC,
      [](const FeatureConfig &cfg)
          -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
        auto created = ExtractorGeneric::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<IFeatureExtractor>(std::move(*created));
      });
  return creators;
}

auto FeatureExtractorFactory::registry() -> RegistryState & {
  static RegistryState state;
  return state;
}

void FeatureExtractorFactory::RegistryState::ensureBuiltinsRegisteredLocked() {
  if (builtins_registered) {
    return;
  }
  creators = buildBuiltins();
  builtins_registered = true;
}

auto FeatureExtractorFactory::registerBackend(std::string_view name,
                                              Creator creator)
    -> std::expected<void, FeatureError> {
  const std::string key = toLowerAscii(name);
  if (key.empty() || !creator) {
    logger::err(LOG_TAG) << "registerBackend: invalid name or creator";
    return std::unexpected(FeatureError::InvalidBackend);
  }
  auto &state = registry();
  const std::scoped_lock lock(state.mtx);
  state.ensureBuiltinsRegisteredLocked();
  state.creators[key] = std::move(creator);
  return {};
}

auto FeatureExtractorFactory::registeredBackends() -> std::vector<std::string> {
  auto &state = registry();
  const std::scoped_lock lock(state.mtx);
  state.ensureBuiltinsRegisteredLocked();
  std::vector<std::string> names;
  names.reserve(state.creators.size());
  for (const auto &entry : state.creators) {
    names.push_back(entry.first);
  }
  return names;
}

auto FeatureExtractorFactory::create(const FeatureConfig &config)
    -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
  if (const auto valid = config.validate(); !valid) {
    return std::unexpected(valid.error());
  }
  const std::string backend = toLowerAscii(config.getBackendName());

  Creator creator;
  {
    auto &state = registry();
    const std::scoped_lock lock(state.mtx);
    state.ensureBuiltinsRegisteredLocked();
    auto iter = state.creators.find(backend);
    if (iter == state.creators.end()) {
      logger::err(LOG_TAG) << "Unknown backend '" << backend << "'";
      return std::unexpected(FeatureError::UnknownBackend);
    }
    creator = iter->second;
  }
  return creator(config);
}

auto FeatureExtractorFactory::createFromYaml(
    std::string_view yaml_path, std::string_view backend_override)
    -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
  auto loaded = ConfigLoader::loadFromYamlFile<FeatureConfig>(yaml_path);
  if (!loaded) {
    logger::err(LOG_TAG) << "Failed to load YAML '" << yaml_path
                         << "': " << ConfigLoader::errorToString(loaded.error());
    return std::unexpected(FeatureError::ConfigError);
  }
  FeatureConfig config = std::move(*loaded);

  if (!backend_override.empty()) {
    const std::string lower_override = toLowerAscii(backend_override);
    if (const auto set_res = config.setBackend(lower_override); !set_res) {
      logger::err(LOG_TAG) << "Unknown backend override '" << backend_override
                           << "'";
      return std::unexpected(FeatureError::UnknownBackend);
    }
  } else {
    const auto extracted = ConfigLoader::extractBackendFromFileName(yaml_path);
    if (extracted && !extracted->empty()) {
      const std::string lower_ext = toLowerAscii(*extracted);
      if (config.str_to_enum.contains(lower_ext)) {
        if (const auto set_res = config.setBackend(lower_ext); !set_res) {
          logger::err(LOG_TAG) << "Unknown backend extracted from filename '"
                               << yaml_path << "': " << lower_ext;
          return std::unexpected(FeatureError::UnknownBackend);
        }
      }
    }
  }
  return create(config);
}

auto FeatureExtractorFactory::createFromEnv(std::string_view backend_override)
    -> std::expected<std::unique_ptr<IFeatureExtractor>, FeatureError> {
  const FeatureConfig schema;
  int explicit_id = NO_EXPLICIT_BACKEND;
  if (!backend_override.empty()) {
    const std::string lower_override = toLowerAscii(backend_override);
    auto iter = schema.str_to_enum.find(lower_override);
    if (iter == schema.str_to_enum.end()) {
      logger::err(LOG_TAG) << "Unknown backend '" << backend_override << "'";
      return std::unexpected(FeatureError::UnknownBackend);
    }
    explicit_id = iter->second;
  }
  auto loaded = ConfigLoader::load<FeatureConfig>(explicit_id);
  if (!loaded) {
    logger::err(LOG_TAG) << "Failed to load config from environment: "
                         << ConfigLoader::errorToString(loaded.error());
    return std::unexpected(FeatureError::ConfigError);
  }
  return create(*loaded);
}

} // namespace feature_extractor
