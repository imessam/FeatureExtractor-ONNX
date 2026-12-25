#include "feature_extractor/base_onnx_extractor.hpp"

#include "feature_extractor/similarity.hpp"
#include "feature_extractor/utils.hpp"

#include <algorithm>
#include <filesystem>
#include <logger.h>
#include <utility>

namespace feature_extractor {

BaseOnnxExtractor::BaseOnnxExtractor(std::string backend_name)
    : backend_name_(std::move(backend_name)) {}

auto BaseOnnxExtractor::elapsedMs(std::chrono::steady_clock::time_point start,
                                  std::chrono::steady_clock::time_point end)
    -> float {
  const auto duration =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
  return static_cast<float>(static_cast<double>(duration.count()) / NS_PER_MS);
}

auto BaseOnnxExtractor::resolveProjectPath(const std::string &path)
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

auto BaseOnnxExtractor::initializeBase(
    const FeatureConfig &config, const std::array<float, 3> &default_mean,
    const std::array<float, 3> &default_std, int fallback_height,
    int fallback_width, ResizeMode default_resize_mode)
    -> std::expected<void, FeatureError> {
  if (const auto valid = config.validate(); !valid) {
    return std::unexpected(valid.error());
  }

  const auto parsed_mean = config.parseFloat3("mean", default_mean);
  const auto parsed_std = config.parseFloat3("std", default_std);
  const auto parsed_resize =
      config.param("resize_mode").empty()
          ? std::expected<ResizeMode, FeatureError>(default_resize_mode)
          : config.resizeMode();
  const auto parsed_pooling = config.poolingMode();
  const auto parsed_max_batch = config.maxBatchSize();
  const auto parsed_opt_batch = config.optBatchSize();
  const auto parsed_min_box = config.minBoxSize();
  const auto parsed_padding = config.cropPadding();
  const auto parsed_width = config.inputWidth();
  const auto parsed_height = config.inputHeight();
  const auto parsed_provider = config.provider();

  if (!parsed_mean || !parsed_std || !parsed_resize || !parsed_pooling ||
      !parsed_max_batch || !parsed_opt_batch || !parsed_min_box ||
      !parsed_padding || !parsed_width || !parsed_height || !parsed_provider) {
    return std::unexpected(FeatureError::InvalidConfig);
  }

  mean_ = *parsed_mean;
  std_dev_ = *parsed_std;
  resize_mode_ = *parsed_resize;
  pooling_mode_ = *parsed_pooling;
  l2_normalize_ = config.l2Normalize();
  max_batch_size_ = *parsed_max_batch;
  min_box_size_ = *parsed_min_box;
  crop_padding_ = *parsed_padding;

  TrtProfileConfig trt_profile;
  trt_profile.min_batch = MIN_BATCH_ONE;
  trt_profile.max_batch = max_batch_size_;
  trt_profile.opt_batch =
      std::clamp(*parsed_opt_batch, MIN_BATCH_ONE, max_batch_size_);
  trt_profile.channels = DEFAULT_CHANNELS;
  trt_profile.height = (*parsed_height > 0) ? *parsed_height : fallback_height;
  trt_profile.width = (*parsed_width > 0) ? *parsed_width : fallback_width;

  const std::string resolved_model = resolveProjectPath(config.modelPath());
  auto created = OnnxRuntimeSession::create(resolved_model, config.device(),
                                            *parsed_provider,
                                            config.trtCachePath(), trt_profile);
  if (!created) {
    logger::err(LOG_TAG) << "Failed to create ONNX Runtime session: "
                         << OnnxUtils::errorToString(created.error());
    return std::unexpected(FeatureError::OnnxRuntimeError);
  }
  session_ = std::move(*created);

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
    logger::err(LOG_TAG) << "Unable to determine valid input dimensions";
    return std::unexpected(FeatureError::InvalidConfig);
  }

  if (const auto warm = session_->warmup(); !warm) {
    logger::err(LOG_TAG) << "ONNX Runtime warmup failed: "
                         << OnnxUtils::errorToString(warm.error());
    return std::unexpected(FeatureError::OnnxRuntimeError);
  }
  return {};
}

auto BaseOnnxExtractor::warmup() -> std::expected<void, FeatureError> {
  if (!session_) {
    return std::unexpected(FeatureError::OnnxRuntimeError);
  }
  if (const auto warm = session_->warmup(); !warm) {
    logger::err(LOG_TAG) << "ONNX Runtime warmup failed: "
                         << OnnxUtils::errorToString(warm.error());
    return std::unexpected(FeatureError::OnnxRuntimeError);
  }
  return {};
}

auto BaseOnnxExtractor::runChunk(
    const std::vector<cv::Mat> &crops,
    const std::vector<detectiondata::Mask> &masks) const
    -> std::expected<BatchExtractionResult, FeatureError> {
  const auto pre_start = std::chrono::steady_clock::now();
  const auto batch_tensor = FeatureUtils::packNchwBatch(
      crops, input_width_, input_height_, input_channels_, resize_mode_, mean_,
      std_dev_);
  if (!batch_tensor) {
    return std::unexpected(batch_tensor.error());
  }
  const auto pre_end = std::chrono::steady_clock::now();

  const auto run_start = std::chrono::steady_clock::now();
  const auto outputs = session_->run(*batch_tensor);
  if (!outputs) {
    logger::err(LOG_TAG) << "ONNX Runtime run failed: "
                         << OnnxUtils::errorToString(outputs.error());
    return std::unexpected(FeatureError::OnnxRuntimeError);
  }
  const auto run_end = std::chrono::steady_clock::now();

  BatchExtractionResult chunk_result;
  chunk_result.features.reserve(crops.size());
  const auto post_start = std::chrono::steady_clock::now();
  for (size_t idx = 0U; idx < crops.size(); ++idx) {
    auto pooled = poolOutput(*outputs, static_cast<int>(idx), masks[idx]);
    if (!pooled) {
      return std::unexpected(pooled.error());
    }
    FeatureVector feature;
    feature.data =
        l2_normalize_ ? Similarity::l2Normalized(*pooled) : std::move(*pooled);
    feature.valid = !feature.data.empty();
    chunk_result.features.push_back(std::move(feature));
  }
  const auto post_end = std::chrono::steady_clock::now();

  chunk_result.timings.preprocess = elapsedMs(pre_start, pre_end);
  chunk_result.timings.ort_run = elapsedMs(run_start, run_end);
  chunk_result.timings.postprocess = elapsedMs(post_start, post_end);
  return chunk_result;
}

auto BaseOnnxExtractor::extract(const cv::Mat &image) const
    -> std::expected<SingleExtractionResult, FeatureError> {
  auto batch = extract(std::vector<cv::Mat>{image});
  if (!batch) {
    return std::unexpected(batch.error());
  }
  SingleExtractionResult result;
  result.timings = batch->timings;
  if (!batch->features.empty()) {
    result.feature = std::move(batch->features.front());
  }
  return result;
}

auto BaseOnnxExtractor::extract(const std::vector<cv::Mat> &images) const
    -> std::expected<BatchExtractionResult, FeatureError> {
  BatchExtractionResult result;
  if (images.empty()) {
    return result;
  }

  const auto total_start = std::chrono::steady_clock::now();
  const int effective_chunk =
      session_->hasStaticBatchOne() ? MIN_BATCH_ONE
                                    : std::max(MIN_BATCH_ONE, max_batch_size_);

  result.features.reserve(images.size());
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
    auto chunk = runChunk(crops, masks);
    if (!chunk) {
      return std::unexpected(chunk.error());
    }
    result.timings.preprocess += chunk->timings.preprocess;
    result.timings.ort_run += chunk->timings.ort_run;
    result.timings.postprocess += chunk->timings.postprocess;
    for (auto &feat : chunk->features) {
      result.features.push_back(std::move(feat));
    }
  }
  const auto total_end = std::chrono::steady_clock::now();
  result.timings.total = elapsedMs(total_start, total_end);
  return result;
}

auto BaseOnnxExtractor::extractFromDetections(
    const cv::Mat &frame,
    const std::vector<detectiondata::Detection> &detections) const
    -> std::expected<BatchExtractionResult, FeatureError> {
  BatchExtractionResult result;
  result.features.assign(detections.size(), FeatureVector{});
  if (detections.empty() || frame.empty()) {
    return result;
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
    auto cropped = FeatureUtils::cropDetection(frame, detections[idx],
                                               crop_padding_, min_box_size_);
    if (cropped.valid) {
      valid_crops.push_back(std::move(cropped.crop));
      valid_masks.push_back(std::move(cropped.mask));
      valid_indices.push_back(idx);
    }
  }
  const auto crop_end = std::chrono::steady_clock::now();
  result.timings.preprocess += elapsedMs(crop_start, crop_end);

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
      auto chunk = runChunk(chunk_crops, chunk_masks);
      if (!chunk) {
        return std::unexpected(chunk.error());
      }
      result.timings.preprocess += chunk->timings.preprocess;
      result.timings.ort_run += chunk->timings.ort_run;
      result.timings.postprocess += chunk->timings.postprocess;
      for (auto &feat : chunk->features) {
        extracted.push_back(std::move(feat));
      }
    }

    for (size_t idx = 0U; idx < valid_indices.size(); ++idx) {
      result.features[valid_indices[idx]] = std::move(extracted[idx]);
    }
  }

  const auto total_end = std::chrono::steady_clock::now();
  result.timings.total = elapsedMs(total_start, total_end);
  return result;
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
