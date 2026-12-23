#pragma once

#include "detection.h"
#include "feature_extractor/types.hpp"
#include <array>
#include <onnxruntime_c_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace feature_extractor {

[[nodiscard]] auto tensor_type_to_string(ONNXTensorElementDataType type)
    -> const char *;

[[nodiscard]] auto shape_to_string(const std::vector<int64_t> &shape)
    -> std::string;

void prepareCrop(const cv::Mat &image, cv::Mat &resized_rgb, int target_w,
                 int target_h, ResizeMode mode);

void packNchwBatch(const std::vector<cv::Mat> &images, cv::Mat &tensor,
                   int target_w, int target_h, int channels, ResizeMode mode,
                   const std::array<float, 3> &mean,
                   const std::array<float, 3> &std_dev);

[[nodiscard]] auto cropDetection(const cv::Mat &frame,
                                 const detectiondata::Detection &det,
                                 float crop_padding, int min_box_size,
                                 cv::Mat &crop_out,
                                 detectiondata::Mask &crop_mask_out) -> bool;

[[nodiscard]] auto poolSequenceTokens(const cv::Mat &output, int batch_idx,
                                      PoolingMode mode, int num_prefix_tokens,
                                      int grid_h, int grid_w,
                                      const detectiondata::Mask &mask)
    -> std::vector<float>;

} // namespace feature_extractor
