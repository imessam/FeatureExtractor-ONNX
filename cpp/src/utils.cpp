#include "feature_extractor/utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <logger.h>
#include <span>

namespace feature_extractor {

auto FeatureUtils::ensureRgb(const cv::Mat &image)
    -> std::expected<cv::Mat, FeatureError> {
  cv::Mat rgb_out;
  if (image.channels() == BGR_CHANNELS) {
    cv::cvtColor(image, rgb_out, cv::COLOR_BGR2RGB);
    return rgb_out;
  }
  if (image.channels() == BGRA_CHANNELS) {
    cv::cvtColor(image, rgb_out, cv::COLOR_BGRA2RGB);
    return rgb_out;
  }
  if (image.channels() == GRAY_CHANNELS) {
    cv::cvtColor(image, rgb_out, cv::COLOR_GRAY2RGB);
    return rgb_out;
  }
  logger::err(LOG_TAG) << "prepareCrop: unsupported image channel count "
                       << image.channels();
  return std::unexpected(FeatureError::InvalidImage);
}

auto FeatureUtils::applyLetterbox(const cv::Mat &rgb_src, int target_w,
                                  int target_h) -> cv::Mat {
  const auto scale_w =
      static_cast<float>(target_w) / static_cast<float>(rgb_src.cols);
  const auto scale_h =
      static_cast<float>(target_h) / static_cast<float>(rgb_src.rows);
  const float scale = std::min(scale_w, scale_h);
  const int new_w = std::clamp(
      static_cast<int>(std::lround(static_cast<float>(rgb_src.cols) * scale)),
      1, target_w);
  const int new_h = std::clamp(
      static_cast<int>(std::lround(static_cast<float>(rgb_src.rows) * scale)),
      1, target_h);

  cv::Mat scaled;
  cv::resize(rgb_src, scaled, cv::Size(new_w, new_h), 0.0, 0.0,
             cv::INTER_LINEAR);

  cv::Mat resized_rgb(target_h, target_w, CV_8UC3,
                      cv::Scalar(LETTERBOX_PAD_VAL, LETTERBOX_PAD_VAL,
                                 LETTERBOX_PAD_VAL));
  const int offset_x = (target_w - new_w) / 2;
  const int offset_y = (target_h - new_h) / 2;
  scaled.copyTo(resized_rgb(cv::Rect(offset_x, offset_y, new_w, new_h)));
  return resized_rgb;
}

auto FeatureUtils::applyCenterCrop(const cv::Mat &rgb_src, int target_w,
                                   int target_h) -> cv::Mat {
  const auto scale_w =
      static_cast<float>(target_w) / static_cast<float>(rgb_src.cols);
  const auto scale_h =
      static_cast<float>(target_h) / static_cast<float>(rgb_src.rows);
  const float scale = std::max(scale_w, scale_h);
  const int new_w = std::max(
      target_w,
      static_cast<int>(std::lround(static_cast<float>(rgb_src.cols) * scale)));
  const int new_h = std::max(
      target_h,
      static_cast<int>(std::lround(static_cast<float>(rgb_src.rows) * scale)));

  cv::Mat scaled;
  cv::resize(rgb_src, scaled, cv::Size(new_w, new_h), 0.0, 0.0,
             cv::INTER_LINEAR);

  const int crop_x = (new_w - target_w) / 2;
  const int crop_y = (new_h - target_h) / 2;
  return scaled(cv::Rect(crop_x, crop_y, target_w, target_h)).clone();
}

auto FeatureUtils::extractTokenSlice(const cv::Mat &output, int batch_idx,
                                     int token_idx, int dim_size)
    -> std::vector<float> {
  const int num_tokens = output.size[DIM_IDX_1];
  const size_t offset =
      ((static_cast<size_t>(batch_idx) * static_cast<size_t>(num_tokens)) +
       static_cast<size_t>(token_idx)) *
      static_cast<size_t>(dim_size);
  const auto total = static_cast<size_t>(output.size[DIM_IDX_0]) *
                     static_cast<size_t>(num_tokens) *
                     static_cast<size_t>(dim_size);
  const std::span<const float> all_data(output.ptr<float>(), total);
  std::vector<float> out(static_cast<size_t>(dim_size));
  const auto slice = all_data.subspan(offset, static_cast<size_t>(dim_size));
  std::ranges::copy(slice, out.begin());
  return out;
}

auto FeatureUtils::computeUnweightedMean(std::span<const float> batch_tokens,
                                         int start_tok, int end_tok,
                                         int dim_size) -> std::vector<float> {
  const int count = end_tok - start_tok;
  if (count <= 0) {
    return {};
  }
  std::vector<float> accum(static_cast<size_t>(dim_size), 0.0F);
  for (int tok = start_tok; tok < end_tok; ++tok) {
    const size_t tok_offset =
        static_cast<size_t>(tok) * static_cast<size_t>(dim_size);
    for (int col = 0; col < dim_size; ++col) {
      accum[static_cast<size_t>(col)] +=
          batch_tokens[tok_offset + static_cast<size_t>(col)];
    }
  }
  const float inv_count = 1.0F / static_cast<float>(count);
  for (float &val : accum) {
    val *= inv_count;
  }
  return accum;
}

auto FeatureUtils::computeMaskedMean(std::span<const float> batch_tokens,
                                     int start_tok, int grid_h, int grid_w,
                                     int dim_size,
                                     const detectiondata::Mask &mask)
    -> std::vector<float> {
  if (mask.empty() || grid_h <= 0 || grid_w <= 0) {
    return {};
  }
  cv::Mat raw_mask(mask.height, mask.width, CV_8UC1);
  std::memcpy(raw_mask.data, mask.data.data(), mask.data.size());
  cv::Mat mask_resized;
  cv::resize(raw_mask, mask_resized, cv::Size(grid_w, grid_h), 0.0, 0.0,
             cv::INTER_AREA);
  cv::Mat mask_f32;
  mask_resized.convertTo(mask_f32, CV_32F, PIXEL_SCALE);

  const int num_patches = grid_h * grid_w;
  const std::span<const float> weights(mask_f32.ptr<float>(),
                                       static_cast<size_t>(num_patches));

  std::vector<float> accum(static_cast<size_t>(dim_size), 0.0F);
  float weight_sum = 0.0F;
  for (int patch_idx = 0; patch_idx < num_patches; ++patch_idx) {
    const float weight = weights[static_cast<size_t>(patch_idx)];
    if (weight <= 0.0F) {
      continue;
    }
    weight_sum += weight;
    const size_t tok_offset =
        static_cast<size_t>(start_tok + patch_idx) *
        static_cast<size_t>(dim_size);
    for (int col = 0; col < dim_size; ++col) {
      accum[static_cast<size_t>(col)] +=
          weight * batch_tokens[tok_offset + static_cast<size_t>(col)];
    }
  }
  if (weight_sum <= MASK_WEIGHT_EPS) {
    return {};
  }
  const float inv_weight = 1.0F / weight_sum;
  for (float &val : accum) {
    val *= inv_weight;
  }
  return accum;
}

auto FeatureUtils::pool4dGlobalAverage(const cv::Mat &output, int batch_idx)
    -> std::vector<float> {
  const int channels = output.size[DIM_IDX_1];
  const int height = output.size[DIM_IDX_2];
  const int width = output.size[DIM_IDX_3];
  const size_t spatial =
      static_cast<size_t>(height) * static_cast<size_t>(width);
  const size_t batch_stride = static_cast<size_t>(channels) * spatial;
  const size_t total =
      static_cast<size_t>(output.size[DIM_IDX_0]) * batch_stride;
  const std::span<const float> all_data(output.ptr<float>(), total);

  std::vector<float> pooled(static_cast<size_t>(channels), 0.0F);
  const float inv_spatial = 1.0F / static_cast<float>(spatial);
  for (int chn = 0; chn < channels; ++chn) {
    const size_t chn_offset =
        (static_cast<size_t>(batch_idx) * batch_stride) +
        (static_cast<size_t>(chn) * spatial);
    double sum = 0.0;
    for (size_t pos = 0U; pos < spatial; ++pos) {
      sum += static_cast<double>(all_data[chn_offset + pos]);
    }
    pooled[static_cast<size_t>(chn)] = static_cast<float>(sum) * inv_spatial;
  }
  return pooled;
}

auto FeatureUtils::resolveCropMask(const cv::Mat &frame,
                                   const detectiondata::Mask &src_mask,
                                   const cv::Rect &orig_rect,
                                   const cv::Rect &padded_rect)
    -> detectiondata::Mask {
  detectiondata::Mask out;
  if (src_mask.empty()) {
    return out;
  }

  cv::Mat full_mask_mat(src_mask.height, src_mask.width, CV_8UC1);
  std::memcpy(full_mask_mat.data, src_mask.data.data(), src_mask.data.size());

  cv::Mat cropped;
  if (src_mask.width == frame.cols && src_mask.height == frame.rows) {
    cropped = full_mask_mat(padded_rect).clone();
  } else {
    cv::Mat resized_orig;
    cv::resize(full_mask_mat, resized_orig,
               cv::Size(orig_rect.width, orig_rect.height), 0.0, 0.0,
               cv::INTER_NEAREST);
    cropped = cv::Mat::zeros(padded_rect.height, padded_rect.width, CV_8UC1);
    const cv::Rect inner = orig_rect & padded_rect;
    if (inner.width > 0 && inner.height > 0) {
      const cv::Rect src_roi(inner.x - orig_rect.x, inner.y - orig_rect.y,
                             inner.width, inner.height);
      const cv::Rect dst_roi(inner.x - padded_rect.x, inner.y - padded_rect.y,
                             inner.width, inner.height);
      resized_orig(src_roi).copyTo(cropped(dst_roi));
    }
  }

  out.width = cropped.cols;
  out.height = cropped.rows;
  const size_t total =
      static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
  out.data.resize(total);
  std::memcpy(out.data.data(), cropped.data, total);
  return out;
}

auto FeatureUtils::prepareCrop(const cv::Mat &image, int target_w, int target_h,
                               ResizeMode mode)
    -> std::expected<cv::Mat, FeatureError> {
  if (image.empty()) {
    logger::err(LOG_TAG) << "prepareCrop: input image is empty";
    return std::unexpected(FeatureError::InvalidImage);
  }
  if (target_w <= 0 || target_h <= 0) {
    logger::err(LOG_TAG) << "prepareCrop: target size must be > 0";
    return std::unexpected(FeatureError::InvalidParameter);
  }

  const auto rgb = ensureRgb(image);
  if (!rgb) {
    return std::unexpected(rgb.error());
  }

  cv::Mat resized_rgb;
  switch (mode) {
  case ResizeMode::STRETCH:
    cv::resize(*rgb, resized_rgb, cv::Size(target_w, target_h), 0.0, 0.0,
               cv::INTER_LINEAR);
    return resized_rgb;
  case ResizeMode::LETTERBOX:
    return applyLetterbox(*rgb, target_w, target_h);
  case ResizeMode::CENTER_CROP:
    return applyCenterCrop(*rgb, target_w, target_h);
  }
  return applyLetterbox(*rgb, target_w, target_h);
}

auto FeatureUtils::packNchwBatch(const std::vector<cv::Mat> &images,
                                 int target_w, int target_h, int channels,
                                 ResizeMode mode,
                                 const std::array<float, 3> &mean,
                                 const std::array<float, 3> &std_dev)
    -> std::expected<cv::Mat, FeatureError> {
  if (images.empty()) {
    logger::err(LOG_TAG) << "packNchwBatch: image batch is empty";
    return std::unexpected(FeatureError::InvalidInput);
  }
  if (channels != COLOR_CHANNELS) {
    logger::err(LOG_TAG)
        << "packNchwBatch: only 3-channel RGB inputs are supported";
    return std::unexpected(FeatureError::InvalidInput);
  }

  const auto batch_size = static_cast<int>(images.size());
  const std::array<int, TENSOR_DIMS_4D> dims{batch_size, channels, target_h,
                                             target_w};
  cv::Mat tensor(TENSOR_DIMS_4D, dims.data(), CV_32F);

  const size_t plane_size =
      static_cast<size_t>(target_h) * static_cast<size_t>(target_w);
  const size_t batch_stride = static_cast<size_t>(channels) * plane_size;
  const size_t total = static_cast<size_t>(batch_size) * batch_stride;
  const std::span<float> dst(tensor.ptr<float>(), total);

  for (size_t img_idx = 0U; img_idx < images.size(); ++img_idx) {
    const auto resized_rgb =
        prepareCrop(images[img_idx], target_w, target_h, mode);
    if (!resized_rgb) {
      return std::unexpected(resized_rgb.error());
    }
    cv::Mat float_rgb;
    resized_rgb->convertTo(float_rgb, CV_32F, PIXEL_SCALE);

    std::vector<cv::Mat> planes(static_cast<size_t>(channels));
    cv::split(float_rgb, planes);

    for (int chn = 0; chn < channels; ++chn) {
      const float mean_val = mean.at(static_cast<size_t>(chn));
      const float inv_std = 1.0F / std_dev.at(static_cast<size_t>(chn));
      const size_t dst_offset =
          (img_idx * batch_stride) + (static_cast<size_t>(chn) * plane_size);
      const std::span<const float> src(
          planes[static_cast<size_t>(chn)].ptr<float>(), plane_size);
      for (size_t pix = 0U; pix < plane_size; ++pix) {
        dst[dst_offset + pix] = (src[pix] - mean_val) * inv_std;
      }
    }
  }
  return tensor;
}

auto FeatureUtils::cropDetection(const cv::Mat &frame,
                                 const detectiondata::Detection &det,
                                 float crop_padding, int min_box_size)
    -> CropResult {
  CropResult result;
  if (frame.empty()) {
    return result;
  }

  int box_x = det.box.x_left;
  int box_y = det.box.y_top;
  int box_w = det.box.width;
  int box_h = det.box.height;

  if (box_w <= 0 || box_h <= 0) {
    box_x = static_cast<int>(std::lround(det.normalized_box.x_left *
                                         static_cast<float>(frame.cols)));
    box_y = static_cast<int>(std::lround(det.normalized_box.y_top *
                                         static_cast<float>(frame.rows)));
    box_w = static_cast<int>(std::lround(det.normalized_box.width *
                                         static_cast<float>(frame.cols)));
    box_h = static_cast<int>(std::lround(det.normalized_box.height *
                                         static_cast<float>(frame.rows)));
  }

  if (box_w < min_box_size || box_h < min_box_size) {
    return result;
  }

  const float pad_w =
      static_cast<float>(box_w) * crop_padding / HALF_DIVISOR;
  const float pad_h =
      static_cast<float>(box_h) * crop_padding / HALF_DIVISOR;

  const int x_start = std::clamp(
      static_cast<int>(std::floor(static_cast<float>(box_x) - pad_w)), 0,
      frame.cols);
  const int y_start = std::clamp(
      static_cast<int>(std::floor(static_cast<float>(box_y) - pad_h)), 0,
      frame.rows);
  const int x_end = std::clamp(
      static_cast<int>(std::ceil(static_cast<float>(box_x + box_w) + pad_w)), 0,
      frame.cols);
  const int y_end = std::clamp(
      static_cast<int>(std::ceil(static_cast<float>(box_y + box_h) + pad_h)), 0,
      frame.rows);

  if (x_end <= x_start || y_end <= y_start) {
    return result;
  }

  const cv::Rect padded_rect(x_start, y_start, x_end - x_start,
                             y_end - y_start);
  const cv::Rect frame_bounds(0, 0, frame.cols, frame.rows);
  const cv::Rect orig_rect =
      cv::Rect(box_x, box_y, box_w, box_h) & frame_bounds;

  result.crop = frame(padded_rect).clone();
  result.mask = resolveCropMask(frame, det.mask, orig_rect, padded_rect);
  result.valid = true;
  return result;
}

auto FeatureUtils::poolSequenceTokens(const cv::Mat &output, int batch_idx,
                                      PoolingMode mode, int num_prefix_tokens,
                                      int grid_h, int grid_w,
                                      const detectiondata::Mask &mask)
    -> std::expected<std::vector<float>, FeatureError> {
  if (output.empty() || !output.isContinuous() || output.type() != CV_32F) {
    logger::err(LOG_TAG)
        << "poolSequenceTokens: output must be non-empty continuous CV_32F";
    return std::unexpected(FeatureError::InvalidOutputShape);
  }
  const int batch_count = output.size[DIM_IDX_0];
  if (batch_idx < 0 || batch_idx >= batch_count) {
    logger::err(LOG_TAG) << "poolSequenceTokens: batch_idx out of range";
    return std::unexpected(FeatureError::InvalidParameter);
  }

  if (output.dims == RANK_2D) {
    const int dim_size = output.size[DIM_IDX_1];
    const size_t offset =
        static_cast<size_t>(batch_idx) * static_cast<size_t>(dim_size);
    const size_t total =
        static_cast<size_t>(batch_count) * static_cast<size_t>(dim_size);
    const std::span<const float> all_data(output.ptr<float>(), total);
    const auto slice = all_data.subspan(offset, static_cast<size_t>(dim_size));
    return std::vector<float>(slice.begin(), slice.end());
  }

  if (output.dims == RANK_4D) {
    return pool4dGlobalAverage(output, batch_idx);
  }

  if (output.dims != RANK_3D) {
    logger::err(LOG_TAG)
        << "poolSequenceTokens: expected 2D, 3D, or 4D output tensor";
    return std::unexpected(FeatureError::InvalidOutputShape);
  }

  const int num_tokens = output.size[DIM_IDX_1];
  const int dim_size = output.size[DIM_IDX_2];
  if (num_tokens <= 0 || dim_size <= 0) {
    logger::err(LOG_TAG) << "poolSequenceTokens: invalid 3D output shape";
    return std::unexpected(FeatureError::InvalidOutputShape);
  }

  if (mode == PoolingMode::NONE || mode == PoolingMode::CLS) {
    return extractTokenSlice(output, batch_idx, 0, dim_size);
  }

  const size_t batch_stride =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(dim_size);
  const size_t total = static_cast<size_t>(batch_count) * batch_stride;
  const std::span<const float> all_data(output.ptr<float>(), total);
  const auto batch_tokens =
      all_data.subspan(static_cast<size_t>(batch_idx) * batch_stride,
                       batch_stride);

  const int safe_prefix =
      std::clamp(num_prefix_tokens, 0, std::max(0, num_tokens - 1));
  std::vector<float> cls_vec;
  if (mode == PoolingMode::CLS_AND_MEAN) {
    cls_vec = extractTokenSlice(output, batch_idx, 0, dim_size);
  }

  std::vector<float> pooled;
  if (mode == PoolingMode::MASK_MEAN && grid_h > 0 && grid_w > 0 &&
      (safe_prefix + (grid_h * grid_w)) <= num_tokens) {
    pooled = computeMaskedMean(batch_tokens, safe_prefix, grid_h, grid_w,
                               dim_size, mask);
  }
  if (pooled.empty()) {
    pooled =
        computeUnweightedMean(batch_tokens, safe_prefix, num_tokens, dim_size);
  }
  if (pooled.empty()) {
    pooled = extractTokenSlice(output, batch_idx, 0, dim_size);
  }

  if (mode == PoolingMode::CLS_AND_MEAN) {
    cls_vec.insert(cls_vec.end(), pooled.begin(), pooled.end());
    return cls_vec;
  }
  return pooled;
}

} // namespace feature_extractor
