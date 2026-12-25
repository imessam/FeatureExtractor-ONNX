#pragma once

#include "feature_extractor/types.hpp"
#include <expected>
#include <opencv2/opencv.hpp>
#include <span>
#include <vector>

namespace feature_extractor {

/**
 * @brief Embedding normalization, cosine metrics, distance matrices, and EMA
 * updates without mutable output parameters or exceptions.
 */
class Similarity {
public:
  [[nodiscard]] static auto l2Normalized(std::span<const float> vec)
      -> std::vector<float>;

  [[nodiscard]] static auto cosineSimilarity(std::span<const float> lhs,
                                             std::span<const float> rhs)
      -> std::expected<float, FeatureError>;

  [[nodiscard]] static auto cosineDistance(std::span<const float> lhs,
                                           std::span<const float> rhs)
      -> std::expected<float, FeatureError>;

  [[nodiscard]] static auto
  computeCosineDistanceMatrix(const std::vector<FeatureVector> &rows,
                              const std::vector<FeatureVector> &cols,
                              float invalid_cost = 1.0F)
      -> std::expected<cv::Mat, FeatureError>;

  [[nodiscard]] static auto updateEmaEmbedding(std::span<const float> track_emb,
                                               std::span<const float> obs_emb,
                                               float alpha = DEFAULT_EMA_ALPHA)
      -> std::expected<std::vector<float>, FeatureError>;

private:
  static constexpr float DEFAULT_EMA_ALPHA = 0.9F;
  static constexpr float NORM_EPSILON = 1.0e-12F;
  static constexpr float MIN_ALPHA = 0.0F;
  static constexpr float MAX_ALPHA = 1.0F;
  static constexpr float MAX_SIMILARITY = 1.0F;
  static constexpr float MIN_SIMILARITY = -1.0F;
  static constexpr const char *LOG_TAG = "Similarity";
};

} // namespace feature_extractor
