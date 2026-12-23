#include "config_loader.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/similarity.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class CliDetail {
public:
  static constexpr auto jsonPrecision() noexcept -> int {
    return JSON_PRECISION;
  }
  static constexpr auto printPrecision() noexcept -> int {
    return PRINT_PRECISION;
  }

private:
  static constexpr int JSON_PRECISION = 8;
  static constexpr int PRINT_PRECISION = 4;
};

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
};

void printUsage(const char *prog) {
  std::cout
      << "Usage: " << prog
      << " [--config <yaml>] [--backend <dinov2|osnet|clip|generic>]"
      << " [--model <onnx>] [--device <cpu|gpu>] [--provider <auto|cpu|cuda|trt>]"
      << " [--pooling <none|cls|mean|mask_mean|cls_and_mean>]"
      << " [--resize-mode <stretch|letterbox|center_crop>] [--no-l2]"
      << " [--save-json <path>] --images <img1> [img2 ...]\n";
}

auto parseArgs(std::span<char *> argv) -> CliArgs {
  CliArgs args;
  for (size_t idx = 1U; idx < argv.size(); ++idx) {
    const std::string opt = argv[idx];
    auto need_value = [&](const char *flag) -> std::string {
      if (idx + 1U >= argv.size()) {
        throw std::invalid_argument(std::string("Missing value for ") + flag);
      }
      ++idx;
      return argv[idx];
    };

    if (opt == "--config") {
      args.config_path = need_value("--config");
    } else if (opt == "--backend") {
      args.backend = need_value("--backend");
    } else if (opt == "--model") {
      args.model_path = need_value("--model");
    } else if (opt == "--device") {
      args.device = need_value("--device");
    } else if (opt == "--provider") {
      args.provider = need_value("--provider");
    } else if (opt == "--pooling") {
      args.pooling = need_value("--pooling");
    } else if (opt == "--resize-mode") {
      args.resize_mode = need_value("--resize-mode");
    } else if (opt == "--save-json") {
      args.save_json = need_value("--save-json");
    } else if (opt == "--no-l2") {
      args.no_l2 = true;
    } else if (opt == "--images") {
      while (idx + 1U < argv.size() && argv[idx + 1U][0] != '-') {
        ++idx;
        args.images.emplace_back(argv[idx]);
      }
    } else if (opt == "--help" || opt == "-h") {
      printUsage(argv.front());
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + opt);
    }
  }
  return args;
}

void writeJson(const std::string &path,
               const feature_extractor::IFeatureExtractor &extractor,
               const std::vector<std::string> &image_paths,
               const std::vector<feature_extractor::FeatureVector> &features,
               const feature_extractor::Timings &timings) {
  const std::filesystem::path out_path(path);
  if (out_path.has_parent_path()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  std::ofstream out(path);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot open JSON output file: " + path);
  }
  out << std::setprecision(CliDetail::jsonPrecision());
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
}

} // namespace

auto main(int argc, char **argv) -> int {
  try {
    const CliArgs args =
        parseArgs(std::span<char *>(argv, static_cast<size_t>(argc)));
    if (args.images.empty()) {
      printUsage(argv[0]);
      return 1;
    }

    feature_extractor::FeatureConfig config;
    if (!args.config_path.empty()) {
      ConfigLoader::loadFromYamlFile(config, args.config_path);
      const std::string extracted =
          ConfigLoader::extractBackendFromFileName(args.config_path);
      if (!extracted.empty() &&
          config.str_to_enum.find(extracted) != config.str_to_enum.end()) {
        config.setBackend(extracted);
      }
    } else if (!args.backend.empty()) {
      auto iter = config.str_to_enum.find(args.backend);
      if (iter == config.str_to_enum.end()) {
        throw std::invalid_argument("Unknown backend: " + args.backend);
      }
      ConfigLoader::load(config, iter->second);
    } else {
      ConfigLoader::load(config);
    }

    if (!args.backend.empty()) {
      config.setBackend(args.backend);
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

    auto extractor = feature_extractor::FeatureExtractorFactory::create(config);

    std::vector<cv::Mat> images;
    images.reserve(args.images.size());
    for (const auto &path : args.images) {
      cv::Mat img = cv::imread(path);
      if (img.empty()) {
        throw std::runtime_error("Failed to read image: " + path);
      }
      images.push_back(std::move(img));
    }

    std::vector<feature_extractor::FeatureVector> features;
    feature_extractor::Timings timings;
    extractor->extract(images, features, timings);

    const size_t dim = features.empty() ? 0U : features.front().data.size();
    std::cout << std::fixed << std::setprecision(CliDetail::printPrecision());
    std::cout << "Backend: " << extractor->backendName()
              << " | Provider: " << extractor->activeProvider()
              << " | Count: " << features.size() << " | Dim: " << dim
              << " | Total: " << timings.total << " ms\n";

    if (features.size() >= 2U) {
      std::cout << "Cosine(0, 1): "
                << feature_extractor::cosineSimilarity(features[0].data,
                                                       features[1].data)
                << "\n";
    }

    if (!args.save_json.empty()) {
      writeJson(args.save_json, *extractor, args.images, features, timings);
      std::cout << "Saved embeddings JSON to: " << args.save_json << "\n";
    }
    return 0;
  } catch (const std::exception &exc) {
    std::cerr << "Error: " << exc.what() << "\n";
    return 1;
  }
}
