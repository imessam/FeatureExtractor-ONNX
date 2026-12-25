#include "config_loader.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/feature_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

class FeatureBenchmarkHelper {
public:
  struct BenchArgs {
    int batch_size{DEFAULT_BATCH_SIZE};
    int iterations{DEFAULT_ITERATIONS};
    int warmup{DEFAULT_WARMUP};
    int sleep_ms{DEFAULT_SLEEP_MS};
    std::string backend{"dinov2"};
    std::string model_path;
    std::string config_path;
    std::string device{"cpu"};
    std::string provider{"auto"};
    std::string input_path{"assets/drone_street.jpg"};
    std::string output_path;
  };

  struct Stats {
    double mean{0.0};
    double median{0.0};
    double std_dev{0.0};
    double min_val{0.0};
    double max_val{0.0};
    double p95{0.0};
  };

  [[nodiscard]] static auto parseArgs(std::span<char *> argv)
      -> std::expected<BenchArgs, std::string> {
    BenchArgs args;
    for (size_t idx = 1U; idx < argv.size(); ++idx) {
      const std::string opt = argv[idx];
      auto next_val =
          [&](const char *flag) -> std::expected<std::string, std::string> {
        if (idx + 1U >= argv.size()) {
          return std::unexpected(std::string("Missing value for ") + flag);
        }
        ++idx;
        return std::string(argv[idx]);
      };
      auto next_int = [&](const char *flag) -> std::expected<int, std::string> {
        auto val = next_val(flag);
        if (!val) {
          return std::unexpected(val.error());
        }
        const auto parsed =
            feature_extractor::FeatureConfig::parseIntValue(flag, *val);
        if (!parsed) {
          return std::unexpected(std::string("Invalid integer for ") + flag);
        }
        return *parsed;
      };
      if (opt == "--batch-size") {
        auto val = next_int("--batch-size");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.batch_size = *val;
      } else if (opt == "--iterations") {
        auto val = next_int("--iterations");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.iterations = *val;
      } else if (opt == "--warmup") {
        auto val = next_int("--warmup");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.warmup = *val;
      } else if (opt == "--sleep") {
        auto val = next_int("--sleep");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.sleep_ms = *val;
      } else if (opt == "--backend") {
        auto val = next_val("--backend");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.backend = std::move(*val);
      } else if (opt == "--model") {
        auto val = next_val("--model");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.model_path = std::move(*val);
      } else if (opt == "--config") {
        auto val = next_val("--config");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.config_path = std::move(*val);
      } else if (opt == "--device") {
        auto val = next_val("--device");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.device = std::move(*val);
      } else if (opt == "--provider") {
        auto val = next_val("--provider");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.provider = std::move(*val);
      } else if (opt == "--input") {
        auto val = next_val("--input");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.input_path = std::move(*val);
      } else if (opt == "--output") {
        auto val = next_val("--output");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.output_path = std::move(*val);
      } else {
        return std::unexpected("Unknown option: " + opt);
      }
    }
    return args;
  }

  [[nodiscard]] static auto computeStats(std::vector<double> values) -> Stats {
    Stats stats;
    if (values.empty()) {
      return stats;
    }
    std::sort(values.begin(), values.end());
    const double count = static_cast<double>(values.size());
    stats.min_val = values.front();
    stats.max_val = values.back();
    stats.mean = std::accumulate(values.begin(), values.end(), 0.0) / count;
    const size_t mid = values.size() / 2U;
    stats.median = (values.size() % 2U == 0U)
                       ? ((values[mid - 1U] + values[mid]) / 2.0)
                       : values[mid];
    const size_t p95_idx = std::min(
        values.size() - 1U,
        static_cast<size_t>(std::floor(P95_RATIO * (count - 1.0))));
    stats.p95 = values[p95_idx];

    double sq_sum = 0.0;
    for (double val : values) {
      const double diff = val - stats.mean;
      sq_sum += diff * diff;
    }
    stats.std_dev = std::sqrt(sq_sum / count);
    return stats;
  }

  [[nodiscard]] static auto formatStatsJson(const std::string &name,
                                            const Stats &stats,
                                            bool trailing_comma)
      -> std::string {
    std::ostringstream out;
    out << std::fixed << std::setprecision(JSON_PRECISION);
    out << "    \"" << name << "\": {"
        << "\"mean\": " << stats.mean << ", \"median\": " << stats.median
        << ", \"std\": " << stats.std_dev << ", \"min\": " << stats.min_val
        << ", \"max\": " << stats.max_val << ", \"p95\": " << stats.p95 << "}"
        << (trailing_comma ? "," : "") << "\n";
    return out.str();
  }

  static constexpr auto msPerSec() noexcept -> double { return MS_PER_SEC; }
  static constexpr auto jsonPrecision() noexcept -> int {
    return JSON_PRECISION;
  }

private:
  static constexpr int DEFAULT_BATCH_SIZE = 1;
  static constexpr int DEFAULT_ITERATIONS = 50;
  static constexpr int DEFAULT_WARMUP = 5;
  static constexpr int DEFAULT_SLEEP_MS = 0;
  static constexpr double MS_PER_SEC = 1000.0;
  static constexpr double P95_RATIO = 0.95;
  static constexpr int JSON_PRECISION = 4;
};

auto main(int argc, char **argv) -> int {
  const auto args_res = FeatureBenchmarkHelper::parseArgs(
      std::span<char *>(argv, static_cast<size_t>(argc)));
  if (!args_res) {
    std::cerr << "Error: " << args_res.error() << "\n";
    return 1;
  }
  const auto &args = *args_res;
  if (args.model_path.empty() && args.config_path.empty()) {
    std::cerr << "Error: Provide --model or --config\n";
    return 1;
  }

  cv::Mat img = cv::imread(args.input_path);
  if (img.empty()) {
    std::cerr << "Error: Cannot open benchmark image: " << args.input_path
              << "\n";
    return 1;
  }
  std::vector<cv::Mat> batch(static_cast<size_t>(args.batch_size), img);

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
  } else {
    auto iter = config.str_to_enum.find(args.backend);
    if (iter != config.str_to_enum.end()) {
      auto loaded =
          ConfigLoader::load<feature_extractor::FeatureConfig>(iter->second);
      if (loaded) {
        config = std::move(*loaded);
      }
    }
  }
  if (const auto res = config.setBackend(args.backend); !res) {
    std::cerr << "Error: Unknown backend: " << args.backend << "\n";
    return 1;
  }
  if (!args.model_path.empty()) {
    config.params["model_path"] = args.model_path;
  }
  config.params["device"] = args.device;
  config.params["provider"] = args.provider;
  config.params["max_batch_size"] =
      std::to_string(std::max(32, args.batch_size));

  auto extractor_res = feature_extractor::FeatureExtractorFactory::create(config);
  if (!extractor_res) {
    std::cerr << "Error: "
              << feature_extractor::FeatureTypeUtils::errorToString(
                     extractor_res.error())
              << "\n";
    return 1;
  }
  auto &extractor = *extractor_res;

  for (int iter = 0; iter < args.warmup; ++iter) {
    const auto warm = extractor->extract(batch);
    if (!warm) {
      std::cerr << "Error: "
                << feature_extractor::FeatureTypeUtils::errorToString(
                       warm.error())
                << "\n";
      return 1;
    }
  }

  std::vector<double> pre_ms;
  std::vector<double> ort_ms;
  std::vector<double> post_ms;
  std::vector<double> total_ms;
  pre_ms.reserve(static_cast<size_t>(args.iterations));
  ort_ms.reserve(static_cast<size_t>(args.iterations));
  post_ms.reserve(static_cast<size_t>(args.iterations));
  total_ms.reserve(static_cast<size_t>(args.iterations));

  for (int iter = 0; iter < args.iterations; ++iter) {
    if (args.sleep_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(args.sleep_ms));
    }
    const auto res = extractor->extract(batch);
    if (!res) {
      std::cerr << "Error: "
                << feature_extractor::FeatureTypeUtils::errorToString(
                       res.error())
                << "\n";
      return 1;
    }
    pre_ms.push_back(static_cast<double>(res->timings.preprocess));
    ort_ms.push_back(static_cast<double>(res->timings.ort_run));
    post_ms.push_back(static_cast<double>(res->timings.postprocess));
    total_ms.push_back(static_cast<double>(res->timings.total));
  }

  const auto pre_stats = FeatureBenchmarkHelper::computeStats(pre_ms);
  const auto ort_stats = FeatureBenchmarkHelper::computeStats(ort_ms);
  const auto post_stats = FeatureBenchmarkHelper::computeStats(post_ms);
  const auto total_stats = FeatureBenchmarkHelper::computeStats(total_ms);

  const double batches_per_sec =
      (total_stats.mean > 0.0)
          ? (FeatureBenchmarkHelper::msPerSec() / total_stats.mean)
          : 0.0;
  const double images_per_sec =
      batches_per_sec * static_cast<double>(args.batch_size);

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "C++ Bench | backend=" << extractor->backendName()
            << " provider=" << extractor->activeProvider() << " model="
            << std::filesystem::path(config.modelPath()).filename().string()
            << " bs=" << args.batch_size << " mean=" << total_stats.mean
            << "ms imgs/s=" << images_per_sec << "\n";

  if (!args.output_path.empty()) {
    const std::filesystem::path out_path(args.output_path);
    if (out_path.has_parent_path()) {
      std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream out(args.output_path);
    if (!out.is_open()) {
      std::cerr << "Error: Cannot open output JSON: " << args.output_path
                << "\n";
      return 1;
    }
    out << std::fixed
        << std::setprecision(FeatureBenchmarkHelper::jsonPrecision());
    out << "{\n";
    out << "  \"runtime\": \"cpp\",\n";
    out << "  \"backend\": \"" << extractor->backendName() << "\",\n";
    out << "  \"provider\": \"" << extractor->activeProvider() << "\",\n";
    out << "  \"model\": \""
        << std::filesystem::path(config.modelPath()).filename().string()
        << "\",\n";
    out << "  \"device\": \"" << args.device << "\",\n";
    out << "  \"batch_size\": " << args.batch_size << ",\n";
    out << "  \"iterations\": " << args.iterations << ",\n";
    out << "  \"warmup\": " << args.warmup << ",\n";
    out << "  \"images_per_sec\": " << images_per_sec << ",\n";
    out << "  \"batches_per_sec\": " << batches_per_sec << ",\n";
    out << "  \"timings_ms\": {\n";
    out << FeatureBenchmarkHelper::formatStatsJson("preprocess", pre_stats,
                                                   true);
    out << FeatureBenchmarkHelper::formatStatsJson("ort_run", ort_stats, true);
    out << FeatureBenchmarkHelper::formatStatsJson("postprocess", post_stats,
                                                   true);
    out << FeatureBenchmarkHelper::formatStatsJson("total", total_stats, false);
    out << "  }\n";
    out << "}\n";
  }
  return 0;
}
