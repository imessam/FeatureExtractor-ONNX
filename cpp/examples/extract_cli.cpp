#include "config_loader.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/similarity.hpp"

#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

class FeatureExtractCli {
public:
  struct CliArgs {
    std::string config_path;
    std::string backend;
    std::string model_path;
    std::string device;
    std::string provider;
    std::string pooling;
    std::string resize_mode;
    std::string save_json;
    std::vector<std::string> images;
    bool no_l2{false};
    bool show_help{false};
  };

  static void printUsage(const char *prog) {
    std::cout
        << "Usage: " << prog
        << " [--config <yaml>] [--backend <dinov2|osnet|clip|generic>]"
        << " [--model <onnx>] [--device <cpu|gpu>] [--provider <auto|cpu|cuda|trt>]"
        << " [--pooling <none|cls|mean|mask_mean|cls_and_mean>]"
        << " [--resize-mode <stretch|letterbox|center_crop>] [--no-l2]"
        << " [--save-json <path>] --images <img1> [img2 ...]\n";
  }

  [[nodiscard]] static auto parseArgs(std::span<char *> argv)
      -> std::expected<CliArgs, std::string> {
    CliArgs args;
    for (size_t idx = 1U; idx < argv.size(); ++idx) {
      const std::string opt = argv[idx];
      auto need_value =
          [&](const char *flag) -> std::expected<std::string, std::string> {
        if (idx + 1U >= argv.size()) {
          return std::unexpected(std::string("Missing value for ") + flag);
        }
        ++idx;
        return std::string(argv[idx]);
      };

      if (opt == "--config") {
        auto val = need_value("--config");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.config_path = std::move(*val);
      } else if (opt == "--backend") {
        auto val = need_value("--backend");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.backend = std::move(*val);
      } else if (opt == "--model") {
        auto val = need_value("--model");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.model_path = std::move(*val);
      } else if (opt == "--device") {
        auto val = need_value("--device");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.device = std::move(*val);
      } else if (opt == "--provider") {
        auto val = need_value("--provider");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.provider = std::move(*val);
      } else if (opt == "--pooling") {
        auto val = need_value("--pooling");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.pooling = std::move(*val);
      } else if (opt == "--resize-mode") {
        auto val = need_value("--resize-mode");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.resize_mode = std::move(*val);
      } else if (opt == "--save-json") {
        auto val = need_value("--save-json");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.save_json = std::move(*val);
      } else if (opt == "--no-l2") {
        args.no_l2 = true;
      } else if (opt == "--images") {
        while (idx + 1U < argv.size() && argv[idx + 1U][0] != '-') {
          ++idx;
          args.images.emplace_back(argv[idx]);
        }
      } else if (opt == "--help" || opt == "-h") {
        args.show_help = true;
        return args;
      } else {
        return std::unexpected("Unknown argument: " + opt);
      }
    }
    return args;
  }

  [[nodiscard]] static auto writeJson(
      const std::string &path,
      const feature_extractor::IFeatureExtractor &extractor,
      const std::vector<std::string> &image_paths,
      const std::vector<feature_extractor::FeatureVector> &features,
      const feature_extractor::Timings &timings)
      -> std::expected<void, std::string> {
    const std::filesystem::path out_path(path);
    if (out_path.has_parent_path()) {
      std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream out(path);
    if (!out.is_open()) {
      return std::unexpected("Cannot open JSON output file: " + path);
    }
    out << std::setprecision(JSON_PRECISION);
    out << "{\n";
    out << "  \"backend\": \"" << extractor.backendName() << "\",\n";
    out << "  \"provider\": \"" << extractor.activeProvider() << "\",\n";
    out << "  \"input_width\": " << extractor.inputWidth() << ",\n";
    out << "  \"input_height\": " << extractor.inputHeight() << ",\n";
    out << "  \"timings_ms\": {\n";
    out << "    \"preprocess\": " << timings.preprocess << ",\n";
    out << "    \"ort_run\": " << timings.ort_run << ",\n";
    out << "    \"postprocess\": " << timings.postprocess << ",\n";
    out << "    \"total\": " << timings.total << "\n";
    out << "  },\n";
    out << "  \"images\": [";
    for (size_t idx = 0U; idx < image_paths.size(); ++idx) {
      if (idx > 0U) {
        out << ", ";
      }
      out << "\"" << image_paths[idx] << "\"";
    }
    out << "],\n";
    out << "  \"embeddings\": [\n";
    for (size_t idx = 0U; idx < features.size(); ++idx) {
      out << "    [";
      const auto &vec = features[idx].data;
      for (size_t dim = 0U; dim < vec.size(); ++dim) {
        if (dim > 0U) {
          out << ", ";
        }
        out << vec[dim];
      }
      out << "]" << ((idx + 1U < features.size()) ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    return {};
  }

  static constexpr auto printPrecision() noexcept -> int {
    return PRINT_PRECISION;
  }

private:
  static constexpr int JSON_PRECISION = 8;
  static constexpr int PRINT_PRECISION = 4;
};

auto main(int argc, char **argv) -> int {
  const auto args_res = FeatureExtractCli::parseArgs(
      std::span<char *>(argv, static_cast<size_t>(argc)));
  if (!args_res) {
    std::cerr << "Error: " << args_res.error() << "\n";
    return 1;
  }
  const auto &args = *args_res;
  if (args.show_help) {
    FeatureExtractCli::printUsage(argv[0]);
    return 0;
  }
  if (args.images.empty()) {
    FeatureExtractCli::printUsage(argv[0]);
    return 1;
  }

  feature_extractor::FeatureConfig config;
  if (!args.config_path.empty()) {
    auto loaded =
        ConfigLoader::loadFromYamlFile<feature_extractor::FeatureConfig>(
            args.config_path);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << "\n";
      return 1;
    }
    config = std::move(*loaded);
    const auto extracted =
        ConfigLoader::extractBackendFromFileName(args.config_path);
    if (extracted && !extracted->empty() &&
        config.str_to_enum.contains(*extracted)) {
      (void)config.setBackend(*extracted);
    }
  } else if (!args.backend.empty()) {
    auto iter = config.str_to_enum.find(args.backend);
    if (iter == config.str_to_enum.end()) {
      std::cerr << "Error: Unknown backend: " << args.backend << "\n";
      return 1;
    }
    auto loaded =
        ConfigLoader::load<feature_extractor::FeatureConfig>(iter->second);
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << "\n";
      return 1;
    }
    config = std::move(*loaded);
  } else {
    auto loaded = ConfigLoader::load<feature_extractor::FeatureConfig>();
    if (!loaded) {
      std::cerr << "Error: " << ConfigLoader::errorToString(loaded.error())
                << "\n";
      return 1;
    }
    config = std::move(*loaded);
  }

  if (!args.backend.empty()) {
    if (const auto res = config.setBackend(args.backend); !res) {
      std::cerr << "Error: Unknown backend: " << args.backend << "\n";
      return 1;
    }
  }
  if (!args.model_path.empty()) {
    config.params["model_path"] = args.model_path;
  }
  if (!args.device.empty()) {
    config.params["device"] = args.device;
  }
  if (!args.provider.empty()) {
    config.params["provider"] = args.provider;
  }
  if (!args.pooling.empty()) {
    config.params["pooling"] = args.pooling;
  }
  if (!args.resize_mode.empty()) {
    config.params["resize_mode"] = args.resize_mode;
  }
  if (args.no_l2) {
    config.params["l2_normalize"] = "false";
  }

  auto extractor_res = feature_extractor::FeatureExtractorFactory::create(config);
  if (!extractor_res) {
    std::cerr << "Error: "
              << feature_extractor::FeatureTypeUtils::errorToString(
                     extractor_res.error())
              << "\n";
    return 1;
  }
  auto &extractor = *extractor_res;

  std::vector<cv::Mat> images;
  images.reserve(args.images.size());
  for (const auto &path : args.images) {
    cv::Mat img = cv::imread(path);
    if (img.empty()) {
      std::cerr << "Error: Failed to read image: " << path << "\n";
      return 1;
    }
    images.push_back(std::move(img));
  }

  const auto extracted = extractor->extract(images);
  if (!extracted) {
    std::cerr << "Error: "
              << feature_extractor::FeatureTypeUtils::errorToString(
                     extracted.error())
              << "\n";
    return 1;
  }
  const auto &features = extracted->features;
  const auto &timings = extracted->timings;

  const size_t dim = features.empty() ? 0U : features.front().data.size();
  std::cout << std::fixed
            << std::setprecision(FeatureExtractCli::printPrecision());
  std::cout << "Backend: " << extractor->backendName()
            << " | Provider: " << extractor->activeProvider()
            << " | Count: " << features.size() << " | Dim: " << dim
            << " | Total: " << timings.total << " ms\n";

  if (features.size() >= 2U) {
    const auto sim = feature_extractor::Similarity::cosineSimilarity(
        features[0].data, features[1].data);
    if (!sim) {
      std::cerr << "Error: "
                << feature_extractor::FeatureTypeUtils::errorToString(
                       sim.error())
                << "\n";
      return 1;
    }
    std::cout << "Cosine(0, 1): " << *sim << "\n";
  }

  if (!args.save_json.empty()) {
    if (const auto res = FeatureExtractCli::writeJson(
            args.save_json, *extractor, args.images, features, timings);
        !res) {
      std::cerr << "Error: " << res.error() << "\n";
      return 1;
    }
    std::cout << "Saved embeddings JSON to: " << args.save_json << "\n";
  }
  return 0;
}
