#pragma once

#include "detection.h"
#include "feature_extractor/types.hpp"
#include <array>
#include <expected>
#include <opencv2/opencv.hpp>
#include <span>
#include <vector>

namespace feature_extractor {

/**
 * @brief Image preprocessing, detection cropping, and token pooling helpers.
 */
class FeatureUtils {
public:
  [[nodiscard]] static auto prepareCrop(const cv::Mat &image, int target_w,
                                        int target_h, ResizeMode mode)
      -> std::expected<cv::Mat, FeatureError>;

  [[nodiscard]] static auto packNchwBatch(
      const std::vector<cv::Mat> &images, int target_w, int target_h,
      int channels, ResizeMode mode, const std::array<float, 3> &mean,
      const std::array<float, 3> &std_dev)
      -> std::expected<cv::Mat, FeatureError>;

  [[nodiscard]] static auto cropDetection(const cv::Mat &frame,
                                          const detectiondata::Detection &det,
                                          float crop_padding, int min_box_size)
      -> CropResult;

  [[nodiscard]] static auto poolSequenceTokens(
      const cv::Mat &output, int batch_idx, PoolingMode mode,
      int num_prefix_tokens, int grid_h, int grid_w,
      const detectiondata::Mask &mask)
      -> std::expected<std::vector<float>, FeatureError>;

private:
  [[nodiscard]] static auto ensureRgb(const cv::Mat &image)
      -> std::expected<cv::Mat, FeatureError>;

  [[nodiscard]] static auto applyLetterbox(const cv::Mat &rgb_src, int target_w,
                                           int target_h) -> cv::Mat;

  [[nodiscard]] static auto applyCenterCrop(const cv::Mat &rgb_src,
                                            int target_w, int target_h)
      -> cv::Mat;

  [[nodiscard]] static auto extractTokenSlice(const cv::Mat &output,
                                              int batch_idx, int token_idx,
                                              int dim_size)
      -> std::vector<float>;

  [[nodiscard]] static auto computeUnweightedMean(
      std::span<const float> batch_tokens, int start_tok, int end_tok,
      int dim_size) -> std::vector<float>;

  [[nodiscard]] static auto computeMaskedMean(
      std::span<const float> batch_tokens, int start_tok, int grid_h,
      int grid_w, int dim_size, const detectiondata::Mask &mask)
      -> std::vector<float>;

  [[nodiscard]] static auto pool4dGlobalAverage(const cv::Mat &output,
                                                int batch_idx)
      -> std::vector<float>;

  [[nodiscard]] static auto resolveCropMask(const cv::Mat &frame,
                                            const detectiondata::Mask &src_mask,
                                            const cv::Rect &orig_rect,
                                            const cv::Rect &padded_rect)
      -> detectiondata::Mask;

  static constexpr float PIXEL_SCALE = 1.0F / 255.0F;
  static constexpr float HALF_DIVISOR = 2.0F;
  static constexpr float MASK_WEIGHT_EPS = 1.0e-6F;
  static constexpr int GRAY_CHANNELS = 1;
  static constexpr int BGR_CHANNELS = 3;
  static constexpr int BGRA_CHANNELS = 4;
  static constexpr int RANK_2D = 2;
  static constexpr int RANK_3D = 3;
  static constexpr int RANK_4D = 4;
  static constexpr int COLOR_CHANNELS = 3;
  static constexpr int TENSOR_DIMS_4D = 4;
  static constexpr int DIM_IDX_0 = 0;
  static constexpr int DIM_IDX_1 = 1;
  static constexpr int DIM_IDX_2 = 2;
  static constexpr int DIM_IDX_3 = 3;
  static constexpr uint8_t LETTERBOX_PAD_VAL = 0U;
  static constexpr const char *LOG_TAG = "FeatureUtils";
};

} // namespace feature_extractor
