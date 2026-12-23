#include "config_loader.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/feature_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

class BenchDetail {
public:
  static constexpr auto defaultBatchSize() noexcept -> int {
    return DEFAULT_BATCH_SIZE;
  }
  static constexpr auto defaultIterations() noexcept -> int {
    return DEFAULT_ITERATIONS;
  }
  static constexpr auto defaultWarmup() noexcept -> int {
    return DEFAULT_WARMUP;
  }
  static constexpr auto defaultSleepMs() noexcept -> int {
    return DEFAULT_SLEEP_MS;
  }
  static constexpr auto msPerSec() noexcept -> double { return MS_PER_SEC; }
  static constexpr auto p95Ratio() noexcept -> double { return P95_RATIO; }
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

struct BenchArgs {
  int batch_size{BenchDetail::defaultBatchSize()};
  int iterations{BenchDetail::defaultIterations()};
  int warmup{BenchDetail::defaultWarmup()};
  int sleep_ms{BenchDetail::defaultSleepMs()};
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

auto parseArgs(std::span<char *> argv) -> BenchArgs {
  BenchArgs args;
  for (size_t idx = 1U; idx < argv.size(); ++idx) {
    const std::string opt = argv[idx];
    auto next_val = [&](const char *flag) -> std::string {
      if (idx + 1U >= argv.size()) {
        throw std::invalid_argument(std::string("Missing value for ") + flag);
      }
      ++idx;
      return argv[idx];
    };
    if (opt == "--batch-size") {
      args.batch_size = std::stoi(next_val("--batch-size"));
    } else if (opt == "--iterations") {
      args.iterations = std::stoi(next_val("--iterations"));
    } else if (opt == "--warmup") {
      args.warmup = std::stoi(next_val("--warmup"));
    } else if (opt == "--sleep") {
      args.sleep_ms = std::stoi(next_val("--sleep"));
    } else if (opt == "--backend") {
      args.backend = next_val("--backend");
    } else if (opt == "--model") {
      args.model_path = next_val("--model");
    } else if (opt == "--config") {
      args.config_path = next_val("--config");
    } else if (opt == "--device") {
      args.device = next_val("--device");
    } else if (opt == "--provider") {
      args.provider = next_val("--provider");
    } else if (opt == "--input") {
      args.input_path = next_val("--input");
    } else if (opt == "--output") {
      args.output_path = next_val("--output");
    } else {
      throw std::invalid_argument("Unknown option: " + opt);
    }
  }
  return args;
}

auto computeStats(std::vector<double> values) -> Stats {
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
      static_cast<size_t>(std::floor(BenchDetail::p95Ratio() * (count - 1.0))));
  stats.p95 = values[p95_idx];

  double sq_sum = 0.0;
  for (double val : values) {
    const double diff = val - stats.mean;
    sq_sum += diff * diff;
  }
  stats.std_dev = std::sqrt(sq_sum / count);
  return stats;
}

void writeStatsJson(std::ostream &out, const std::string &name,
                    const Stats &stats, bool trailing_comma) {
  out << "    \"" << name << "\": {"
      << "\"mean\": " << stats.mean << ", \"median\": " << stats.median
      << ", \"std\": " << stats.std_dev << ", \"min\": " << stats.min_val
      << ", \"max\": " << stats.max_val << ", \"p95\": " << stats.p95 << "}"
      << (trailing_comma ? "," : "") << "\n";
}

} // namespace

auto main(int argc, char **argv) -> int {
  try {
    const BenchArgs args =
        parseArgs(std::span<char *>(argv, static_cast<size_t>(argc)));
    if (args.model_path.empty() && args.config_path.empty()) {
      throw std::invalid_argument("Provide --model or --config");
    }

    cv::Mat img = cv::imread(args.input_path);
    if (img.empty()) {
      throw std::runtime_error("Cannot open benchmark image: " +
                               args.input_path);
    }
    std::vector<cv::Mat> batch(static_cast<size_t>(args.batch_size), img);

    feature_extractor::FeatureConfig config;
    if (!args.config_path.empty()) {
      ConfigLoader::loadFromYamlFile(config, args.config_path);
    } else {
      auto iter = config.str_to_enum.find(args.backend);
      if (iter != config.str_to_enum.end()) {
        ConfigLoader::load(config, iter->second);
      }
    }
    config.setBackend(args.backend);
    if (!args.model_path.empty()) {
      config.params["model_path"] = args.model_path;
    }
    config.params["device"] = args.device;
    config.params["provider"] = args.provider;
    config.params["max_batch_size"] = std::to_string(std::max(32, args.batch_size));

    auto extractor = feature_extractor::FeatureExtractorFactory::create(config);
    std::vector<feature_extractor::FeatureVector> features;
    feature_extractor::Timings timings;

    for (int iter = 0; iter < args.warmup; ++iter) {
      extractor->extract(batch, features, timings);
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
      extractor->extract(batch, features, timings);
      pre_ms.push_back(static_cast<double>(timings.preprocess));
      ort_ms.push_back(static_cast<double>(timings.ort_run));
      post_ms.push_back(static_cast<double>(timings.postprocess));
      total_ms.push_back(static_cast<double>(timings.total));
    }

    const Stats pre_stats = computeStats(pre_ms);
    const Stats ort_stats = computeStats(ort_ms);
    const Stats post_stats = computeStats(post_ms);
    const Stats total_stats = computeStats(total_ms);

    const double batches_per_sec =
        (total_stats.mean > 0.0) ? (BenchDetail::msPerSec() / total_stats.mean)
                                 : 0.0;
    const double images_per_sec =
        batches_per_sec * static_cast<double>(args.batch_size);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "C++ Bench | backend=" << extractor->backendName()
              << " provider=" << extractor->activeProvider()
              << " model=" << std::filesystem::path(config.modelPath()).filename().string()
              << " bs=" << args.batch_size
              << " mean=" << total_stats.mean << "ms"
              << " imgs/s=" << images_per_sec << "\n";

    if (!args.output_path.empty()) {
      const std::filesystem::path out_path(args.output_path);
      if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
      }
      std::ofstream out(args.output_path);
      if (!out.is_open()) {
        throw std::runtime_error("Cannot open output JSON: " +
                                 args.output_path);
      }
      out << std::fixed << std::setprecision(BenchDetail::jsonPrecision());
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
      writeStatsJson(out, "preprocess", pre_stats, true);
      writeStatsJson(out, "ort_run", ort_stats, true);
      writeStatsJson(out, "postprocess", post_stats, true);
      writeStatsJson(out, "total", total_stats, false);
      out << "  }\n";
      out << "}\n";
    }
    return 0;
  } catch (const std::exception &exc) {
    std::cerr << "Error: " << exc.what() << "\n";
    return 1;
  }
}
