#include "feature_extractor/base_onnx_extractor.hpp"

#include "feature_extractor/similarity.hpp"
#include "feature_extractor/utils.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace feature_extractor {

namespace {

class BaseDetail {
public:
  [[nodiscard]] static auto
  elapsedMs(std::chrono::steady_clock::time_point start,
            std::chrono::steady_clock::time_point end) -> float {
    const auto duration =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
    return static_cast<float>(static_cast<double>(duration.count()) /
                              NS_PER_MS);
  }

  [[nodiscard]] static auto resolveProjectPath(const std::string &path)
      -> std::string {
    const std::filesystem::path candidate(path);
    if (candidate.is_absolute() || std::filesystem::exists(candidate)) {
      return path;
    }
#ifdef SOURCE_ROOT_FEATURE_EXTRACTOR
    const std::filesystem::path root(FE_XSTR(SOURCE_ROOT_FEATURE_EXTRACTOR));
    const std::filesystem::path joined = root / candidate;
    if (std::filesystem::exists(joined)) {
      return joined.string();
    }
#endif
    return path;
  }

private:
  static constexpr double NS_PER_MS = 1.0e6;
};

} // namespace

BaseOnnxExtractor::BaseOnnxExtractor(
    const FeatureConfig &config, std::string backend_name,
    const std::array<float, 3> &default_mean,
    const std::array<float, 3> &default_std, int fallback_height,
    int fallback_width, ResizeMode default_resize_mode)
    : backend_name_(std::move(backend_name)),
      mean_(config.parseFloat3("mean", default_mean)),
      std_dev_(config.parseFloat3("std", default_std)),
      resize_mode_(config.param("resize_mode").empty() ? default_resize_mode
                                                       : config.resizeMode()),
      pooling_mode_(config.poolingMode()),
      l2_normalize_(config.l2Normalize()),
      max_batch_size_(config.maxBatchSize()),
      min_box_size_(config.minBoxSize()),
      crop_padding_(config.cropPadding()) {
  config.validate();

  const int cfg_width = config.inputWidth();
  const int cfg_height = config.inputHeight();

  TrtProfileConfig trt_profile;
  trt_profile.min_batch = MIN_BATCH_ONE;
  trt_profile.max_batch = max_batch_size_;
  trt_profile.opt_batch =
      std::clamp(config.optBatchSize(), MIN_BATCH_ONE, max_batch_size_);
  trt_profile.channels = DEFAULT_CHANNELS;
  trt_profile.height = (cfg_height > 0) ? cfg_height : fallback_height;
  trt_profile.width = (cfg_width > 0) ? cfg_width : fallback_width;

  const std::string resolved_model =
      BaseDetail::resolveProjectPath(config.modelPath());
  session_ = std::make_unique<OnnxRuntimeSession>(
      resolved_model, config.device(), config.provider(), config.trtCachePath(),
      trt_profile);

  const auto input_shape = session_->getInputShape();
  if (input_shape.size() == TENSOR_DIMS_4D) {
    if (input_shape[CHANNEL_DIM_IDX] > 0) {
      input_channels_ = static_cast<int>(input_shape[CHANNEL_DIM_IDX]);
    }
    input_height_ = (input_shape[HEIGHT_DIM_IDX] > 0)
                        ? static_cast<int>(input_shape[HEIGHT_DIM_IDX])
                        : trt_profile.height;
    input_width_ = (input_shape[WIDTH_DIM_IDX] > 0)
                       ? static_cast<int>(input_shape[WIDTH_DIM_IDX])
                       : trt_profile.width;
  } else {
    input_height_ = trt_profile.height;
    input_width_ = trt_profile.width;
  }

  if (input_height_ <= 0 || input_width_ <= 0) {
    throw std::invalid_argument(
        "BaseOnnxExtractor: unable to determine valid input dimensions");
  }

  session_->warmup();
}

void BaseOnnxExtractor::warmup() { session_->warmup(); }

void BaseOnnxExtractor::runChunk(
    const std::vector<cv::Mat> &crops,
    const std::vector<detectiondata::Mask> &masks,
    std::vector<FeatureVector> &out_features, Timings &accum_timings) const {
  const auto pre_start = std::chrono::steady_clock::now();
  cv::Mat batch_tensor;
  packNchwBatch(crops, batch_tensor, input_width_, input_height_,
                input_channels_, resize_mode_, mean_, std_dev_);
  const auto pre_end = std::chrono::steady_clock::now();

  std::vector<cv::Mat> outputs;
  const auto run_start = std::chrono::steady_clock::now();
  session_->run(batch_tensor, outputs);
  const auto run_end = std::chrono::steady_clock::now();

  const auto post_start = std::chrono::steady_clock::now();
  for (size_t idx = 0U; idx < crops.size(); ++idx) {
    FeatureVector feature;
    feature.data = poolOutput(outputs, static_cast<int>(idx), masks[idx]);
    if (l2_normalize_) {
      l2Normalize(feature.data);
    }
    feature.valid = !feature.data.empty();
    out_features.push_back(std::move(feature));
  }
  const auto post_end = std::chrono::steady_clock::now();

  accum_timings.preprocess += BaseDetail::elapsedMs(pre_start, pre_end);
  accum_timings.ort_run += BaseDetail::elapsedMs(run_start, run_end);
  accum_timings.postprocess += BaseDetail::elapsedMs(post_start, post_end);
}

void BaseOnnxExtractor::extract(const cv::Mat &image, FeatureVector &feature,
                                Timings &timings) const {
  std::vector<FeatureVector> features;
  extract(std::vector<cv::Mat>{image}, features, timings);
  if (features.empty()) {
    feature = FeatureVector{};
  } else {
    feature = std::move(features.front());
  }
}

void BaseOnnxExtractor::extract(const std::vector<cv::Mat> &images,
                                std::vector<FeatureVector> &features,
                                Timings &timings) const {
  features.clear();
  timings = Timings{};
  if (images.empty()) {
    return;
  }

  const auto total_start = std::chrono::steady_clock::now();
  const int effective_chunk =
      session_->hasStaticBatchOne() ? MIN_BATCH_ONE
                                    : std::max(MIN_BATCH_ONE, max_batch_size_);

  features.reserve(images.size());
  for (size_t offset = 0U; offset < images.size();
       offset += static_cast<size_t>(effective_chunk)) {
    const size_t end =
        std::min(offset + static_cast<size_t>(effective_chunk), images.size());
    std::vector<cv::Mat> crops;
    std::vector<detectiondata::Mask> masks;
    crops.reserve(end - offset);
    masks.resize(end - offset);
    for (size_t idx = offset; idx < end; ++idx) {
      crops.push_back(images[idx]);
    }
    runChunk(crops, masks, features, timings);
  }
  const auto total_end = std::chrono::steady_clock::now();
  timings.total = BaseDetail::elapsedMs(total_start, total_end);
}

void BaseOnnxExtractor::extractFromDetections(
    const cv::Mat &frame,
    const std::vector<detectiondata::Detection> &detections,
    std::vector<FeatureVector> &features, Timings &timings) const {
  features.assign(detections.size(), FeatureVector{});
  timings = Timings{};
  if (detections.empty() || frame.empty()) {
    return;
  }

  const auto total_start = std::chrono::steady_clock::now();
  const auto crop_start = std::chrono::steady_clock::now();

  std::vector<cv::Mat> valid_crops;
  std::vector<detectiondata::Mask> valid_masks;
  std::vector<size_t> valid_indices;
  valid_crops.reserve(detections.size());
  valid_masks.reserve(detections.size());
  valid_indices.reserve(detections.size());

  for (size_t idx = 0U; idx < detections.size(); ++idx) {
    cv::Mat crop;
    detectiondata::Mask mask;
    if (cropDetection(frame, detections[idx], crop_padding_, min_box_size_,
                      crop, mask)) {
      valid_crops.push_back(std::move(crop));
      valid_masks.push_back(std::move(mask));
      valid_indices.push_back(idx);
    }
  }
  const auto crop_end = std::chrono::steady_clock::now();
  timings.preprocess += BaseDetail::elapsedMs(crop_start, crop_end);

  if (!valid_crops.empty()) {
    const int effective_chunk =
        session_->hasStaticBatchOne()
            ? MIN_BATCH_ONE
            : std::max(MIN_BATCH_ONE, max_batch_size_);
    std::vector<FeatureVector> extracted;
    extracted.reserve(valid_crops.size());

    for (size_t offset = 0U; offset < valid_crops.size();
         offset += static_cast<size_t>(effective_chunk)) {
      const size_t end = std::min(offset + static_cast<size_t>(effective_chunk),
                                  valid_crops.size());
      std::vector<cv::Mat> chunk_crops;
      std::vector<detectiondata::Mask> chunk_masks;
      chunk_crops.reserve(end - offset);
      chunk_masks.reserve(end - offset);
      for (size_t idx = offset; idx < end; ++idx) {
        chunk_crops.push_back(valid_crops[idx]);
        chunk_masks.push_back(valid_masks[idx]);
      }
      runChunk(chunk_crops, chunk_masks, extracted, timings);
    }

    for (size_t idx = 0U; idx < valid_indices.size(); ++idx) {
      features[valid_indices[idx]] = std::move(extracted[idx]);
    }
  }

  const auto total_end = std::chrono::steady_clock::now();
  timings.total = BaseDetail::elapsedMs(total_start, total_end);
}

auto BaseOnnxExtractor::backendName() const -> std::string {
  return backend_name_;
}

auto BaseOnnxExtractor::activeProvider() const -> std::string {
  return session_->getActiveProvider();
}

auto BaseOnnxExtractor::inputWidth() const noexcept -> int {
  return input_width_;
}

auto BaseOnnxExtractor::inputHeight() const noexcept -> int {
  return input_height_;
}

} // namespace feature_extractor
