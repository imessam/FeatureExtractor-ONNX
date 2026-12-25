#include "config_loader.h"
#include "detection.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/feature_config.hpp"
#include "feature_extractor/similarity.hpp"

#include <algorithm>
#include <array>
#include <expected>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

class FeatureDemoApp {
public:
  struct DemoArgs {
    std::string config_path;
    std::string backend;
    std::string model_path;
    std::string device{"cpu"};
    std::string image_path{"assets/drone_street.jpg"};
    std::string output_path{"output/demo_feature_cpp.jpg"};
  };

  [[nodiscard]] static auto parseArgs(std::span<char *> argv)
      -> std::expected<DemoArgs, std::string> {
    DemoArgs args;
    for (size_t idx = 1U; idx < argv.size(); ++idx) {
      const std::string opt = argv[idx];
      auto next_val = [&](const char *flag) -> std::expected<std::string, std::string> {
        if (idx + 1U >= argv.size()) {
          return std::unexpected(std::string("Missing value for ") + flag);
        }
        ++idx;
        return std::string(argv[idx]);
      };
      if (opt == "--config") {
        auto val = next_val("--config");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.config_path = std::move(*val);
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
      } else if (opt == "--device") {
        auto val = next_val("--device");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.device = std::move(*val);
      } else if (opt == "--image") {
        auto val = next_val("--image");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.image_path = std::move(*val);
      } else if (opt == "--output") {
        auto val = next_val("--output");
        if (!val) {
          return std::unexpected(val.error());
        }
        args.output_path = std::move(*val);
      }
    }
    return args;
  }

  [[nodiscard]] static auto buildDemoDetections(int img_w, int img_h)
      -> std::pair<std::vector<detectiondata::Detection>,
                   std::vector<std::string>> {
    struct BoxSpec {
      float x_norm;
      float y_norm;
      float w_norm;
      float h_norm;
      const char *label;
    };
    static constexpr std::array<BoxSpec, 4> SPECS{{
        {0.08F, 0.52F, 0.16F, 0.16F, "Obj 0"},
        {0.34F, 0.44F, 0.15F, 0.16F, "Obj 1"},
        {0.58F, 0.48F, 0.16F, 0.16F, "Obj 2"},
        {0.78F, 0.55F, 0.15F, 0.16F, "Obj 3"},
    }};

    std::vector<detectiondata::Detection> dets;
    std::vector<std::string> labels;
    for (const auto &spec : SPECS) {
      detectiondata::Detection det;
      det.box = detectiondata::BoundingBox(
          static_cast<int>(spec.x_norm * static_cast<float>(img_w)),
          static_cast<int>(spec.y_norm * static_cast<float>(img_h)),
          static_cast<int>(spec.w_norm * static_cast<float>(img_w)),
          static_cast<int>(spec.h_norm * static_cast<float>(img_h)));
      det.conf = 1.0F;
      det.class_id = 0;
      dets.push_back(det);
      labels.emplace_back(spec.label);
    }

    detectiondata::Detection shifted = dets.front();
    shifted.box.x_left =
        std::min(img_w - shifted.box.width, shifted.box.x_left + SHIFT_PIXELS_X);
    shifted.box.y_top =
        std::min(img_h - shifted.box.height, shifted.box.y_top + SHIFT_PIXELS_Y);
    dets.push_back(shifted);
    labels.emplace_back("Obj 0'");
    return {dets, labels};
  }

  [[nodiscard]] static auto renderHeatmapPanel(
      const cv::Mat &sim_mat, const std::vector<std::string> &labels,
      const std::string &title, int panel_h) -> cv::Mat {
    const int count = sim_mat.rows;
    const int map_size = count * CELL_SIZE;
    const int panel_w = map_size + (PANEL_PAD * 2) + 48;
    cv::Mat panel(std::max(panel_h, map_size + HEADER_HEIGHT + (PANEL_PAD * 2)),
                  panel_w, CV_8UC3, cv::Scalar(24, 24, 28));

    cv::putText(panel, title, cv::Point(PANEL_PAD, 32), cv::FONT_HERSHEY_SIMPLEX,
                FONT_SCALE_TITLE, cv::Scalar(240, 240, 240), 2);

    const int origin_x = PANEL_PAD + 48;
    const int origin_y = HEADER_HEIGHT + PANEL_PAD;

    for (int row = 0; row < count; ++row) {
      cv::putText(panel, labels[static_cast<size_t>(row)],
                  cv::Point(8, origin_y + (row * CELL_SIZE) + 42),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(210, 210, 210), 1);
      cv::putText(panel, labels[static_cast<size_t>(row)],
                  cv::Point(origin_x + (row * CELL_SIZE) + 8, origin_y - 8),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(210, 210, 210), 1);

      for (int col = 0; col < count; ++col) {
        const float val = std::clamp(sim_mat.at<float>(row, col), 0.0F, 1.0F);
        const auto gray = static_cast<uint8_t>(val * COLOR_MAX);
        cv::Mat one_px(1, 1, CV_8UC1, cv::Scalar(gray));
        cv::Mat color_px;
        cv::applyColorMap(one_px, color_px, cv::COLORMAP_VIRIDIS);
        const cv::Vec3b bgr = color_px.at<cv::Vec3b>(0, 0);

        const cv::Rect cell(origin_x + (col * CELL_SIZE),
                            origin_y + (row * CELL_SIZE), CELL_SIZE, CELL_SIZE);
        cv::rectangle(panel, cell, cv::Scalar(bgr[0], bgr[1], bgr[2]),
                      cv::FILLED);
        cv::rectangle(panel, cell, cv::Scalar(20, 20, 20), 1);

        std::ostringstream text;
        text << std::fixed << std::setprecision(2) << val;
        const cv::Scalar txt_col =
            (val > 0.6F) ? cv::Scalar(15, 15, 15) : cv::Scalar(240, 240, 240);
        cv::putText(panel, text.str(), cv::Point(cell.x + 12, cell.y + 42),
                    cv::FONT_HERSHEY_SIMPLEX, FONT_SCALE_LABEL, txt_col, 1);
      }
    }
    return panel;
  }

  static constexpr auto printPrecision() noexcept -> int {
    return PRINT_PRECISION;
  }
  static constexpr auto lineThickness() noexcept -> int {
    return LINE_THICKNESS;
  }
  static constexpr auto fontScaleLabel() noexcept -> double {
    return FONT_SCALE_LABEL;
  }

private:
  static constexpr int CELL_SIZE = 72;
  static constexpr int PANEL_PAD = 24;
  static constexpr int HEADER_HEIGHT = 48;
  static constexpr int LINE_THICKNESS = 2;
  static constexpr int PRINT_PRECISION = 3;
  static constexpr int SHIFT_PIXELS_X = 8;
  static constexpr int SHIFT_PIXELS_Y = 6;
  static constexpr double FONT_SCALE_TITLE = 0.7;
  static constexpr double FONT_SCALE_LABEL = 0.55;
  static constexpr double COLOR_MAX = 255.0;
};

auto main(int argc, char **argv) -> int {
  const auto args_res =
      FeatureDemoApp::parseArgs(std::span<char *>(argv, static_cast<size_t>(argc)));
  if (!args_res) {
    std::cerr << "Error: " << args_res.error() << "\n";
    return 1;
  }
  const auto &args = *args_res;

  cv::Mat frame = cv::imread(args.image_path);
  if (frame.empty()) {
    std::cerr << "Error: Cannot open demo image: " << args.image_path << "\n";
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
  config.params["device"] = args.device;

  auto extractor_res = feature_extractor::FeatureExtractorFactory::create(config);
  if (!extractor_res) {
    std::cerr << "Error: "
              << feature_extractor::FeatureTypeUtils::errorToString(
                     extractor_res.error())
              << "\n";
    return 1;
  }
  auto &extractor = *extractor_res;

  const auto [detections, labels] =
      FeatureDemoApp::buildDemoDetections(frame.cols, frame.rows);
  const auto extracted = extractor->extractFromDetections(frame, detections);
  if (!extracted) {
    std::cerr << "Error: "
              << feature_extractor::FeatureTypeUtils::errorToString(
                     extracted.error())
              << "\n";
    return 1;
  }
  const auto &features = extracted->features;
  const auto &timings = extracted->timings;

  const int count = static_cast<int>(features.size());
  cv::Mat sim_mat(count, count, CV_32F, cv::Scalar(0.0F));
  std::cout << std::fixed << std::setprecision(FeatureDemoApp::printPrecision());
  std::cout << "C++ Demo | Backend: " << extractor->backendName()
            << " | Provider: " << extractor->activeProvider()
            << " | Crops: " << count << " | Total: " << timings.total
            << " ms\nCosine similarity matrix:\n";
  for (int row = 0; row < count; ++row) {
    std::cout << "  " << labels[static_cast<size_t>(row)] << ": ";
    for (int col = 0; col < count; ++col) {
      const auto sim = feature_extractor::Similarity::cosineSimilarity(
          features[static_cast<size_t>(row)].data,
          features[static_cast<size_t>(col)].data);
      if (!sim) {
        std::cerr << "Error: "
                  << feature_extractor::FeatureTypeUtils::errorToString(
                         sim.error())
                  << "\n";
        return 1;
      }
      sim_mat.at<float>(row, col) = *sim;
      std::cout << std::setw(6) << *sim << " ";
    }
    std::cout << "\n";
  }

  cv::Mat annotated = frame.clone();
  const std::array<cv::Scalar, 5> palette{{
      cv::Scalar(80, 220, 100),
      cv::Scalar(240, 170, 60),
      cv::Scalar(220, 90, 220),
      cv::Scalar(60, 140, 250),
      cv::Scalar(0, 255, 255),
  }};
  for (size_t idx = 0U; idx < detections.size(); ++idx) {
    const auto &box = detections[idx].box;
    const cv::Scalar color = palette.at(idx % palette.size());
    cv::rectangle(annotated,
                  cv::Rect(box.x_left, box.y_top, box.width, box.height), color,
                  FeatureDemoApp::lineThickness());
    const int text_y = (idx == 4U) ? box.y_top + box.height + 18
                                   : std::max(18, box.y_top - 6);
    cv::putText(annotated, labels[idx], cv::Point(box.x_left, text_y),
                cv::FONT_HERSHEY_SIMPLEX, FeatureDemoApp::fontScaleLabel(),
                color, 2);
  }

  const std::string title =
      "Cosine Similarity (" + extractor->backendName() + ")";
  cv::Mat heatmap = FeatureDemoApp::renderHeatmapPanel(sim_mat, labels, title,
                                                       annotated.rows);
  if (annotated.rows != heatmap.rows) {
    cv::resize(annotated, annotated,
               cv::Size(static_cast<int>(static_cast<double>(annotated.cols) *
                                         static_cast<double>(heatmap.rows) /
                                         static_cast<double>(annotated.rows)),
                        heatmap.rows));
  }

  cv::Mat combined;
  cv::hconcat(annotated, heatmap, combined);
  const std::filesystem::path out_path(args.output_path);
  if (out_path.has_parent_path()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  if (!cv::imwrite(args.output_path, combined)) {
    std::cerr << "Error: Failed to save demo image: " << args.output_path
              << "\n";
    return 1;
  }
  std::cout << "Saved C++ demo visualization to: " << args.output_path << "\n";
  return 0;
}
