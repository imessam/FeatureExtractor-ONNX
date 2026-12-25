#include "feature_extractor/similarity.hpp"

#include <cmath>
#include <logger.h>

namespace feature_extractor {

auto Similarity::l2Normalized(std::span<const float> vec)
    -> std::vector<float> {
  std::vector<float> out(vec.begin(), vec.end());
  double sum_sq = 0.0;
  for (float val : out) {
    sum_sq += static_cast<double>(val) * static_cast<double>(val);
  }
  const auto norm = static_cast<float>(std::sqrt(sum_sq));
  if (norm <= NORM_EPSILON) {
    return out;
  }
  for (float &val : out) {
    val /= norm;
  }
  return out;
}

auto Similarity::cosineSimilarity(std::span<const float> lhs,
                                  std::span<const float> rhs)
    -> std::expected<float, FeatureError> {
  if (lhs.size() != rhs.size()) {
    logger::err(LOG_TAG) << "cosineSimilarity: embedding dimensions do not match ("
                         << lhs.size() << " vs " << rhs.size() << ")";
    return std::unexpected(FeatureError::DimensionMismatch);
  }
  if (lhs.empty()) {
    return 0.0F;
  }
  double dot = 0.0;
  double norm_lhs_sq = 0.0;
  double norm_rhs_sq = 0.0;
  for (size_t idx = 0U; idx < lhs.size(); ++idx) {
    const auto left_val = static_cast<double>(lhs[idx]);
    const auto right_val = static_cast<double>(rhs[idx]);
    dot += left_val * right_val;
    norm_lhs_sq += left_val * left_val;
    norm_rhs_sq += right_val * right_val;
  }
  const double denom = std::sqrt(norm_lhs_sq) * std::sqrt(norm_rhs_sq);
  if (denom <= static_cast<double>(NORM_EPSILON)) {
    return 0.0F;
  }
  const auto sim = static_cast<float>(dot / denom);
  if (sim > MAX_SIMILARITY) {
    return MAX_SIMILARITY;
  }
  if (sim < MIN_SIMILARITY) {
    return MIN_SIMILARITY;
  }
  return sim;
}

auto Similarity::cosineDistance(std::span<const float> lhs,
                                std::span<const float> rhs)
    -> std::expected<float, FeatureError> {
  const auto sim = cosineSimilarity(lhs, rhs);
  if (!sim) {
    return std::unexpected(sim.error());
  }
  return MAX_SIMILARITY - *sim;
}

auto Similarity::computeCosineDistanceMatrix(
    const std::vector<FeatureVector> &rows,
    const std::vector<FeatureVector> &cols, float invalid_cost)
    -> std::expected<cv::Mat, FeatureError> {
  cv::Mat matrix(static_cast<int>(rows.size()), static_cast<int>(cols.size()),
                 CV_32F, cv::Scalar(invalid_cost));
  for (size_t row_idx = 0U; row_idx < rows.size(); ++row_idx) {
    const auto &row_feat = rows[row_idx];
    if (!row_feat.valid || row_feat.data.empty()) {
      continue;
    }
    for (size_t col_idx = 0U; col_idx < cols.size(); ++col_idx) {
      const auto &col_feat = cols[col_idx];
      if (!col_feat.valid || col_feat.data.empty()) {
        continue;
      }
      const auto dist = cosineDistance(row_feat.data, col_feat.data);
      if (!dist) {
        return std::unexpected(dist.error());
      }
      matrix.at<float>(static_cast<int>(row_idx), static_cast<int>(col_idx)) =
          *dist;
    }
  }
  return matrix;
}

auto Similarity::updateEmaEmbedding(std::span<const float> track_emb,
                                    std::span<const float> obs_emb, float alpha)
    -> std::expected<std::vector<float>, FeatureError> {
  if (obs_emb.empty()) {
    return std::vector<float>(track_emb.begin(), track_emb.end());
  }
  if (alpha < MIN_ALPHA || alpha > MAX_ALPHA) {
    logger::err(LOG_TAG) << "updateEmaEmbedding: alpha must be within [0.0, 1.0]";
    return std::unexpected(FeatureError::InvalidParameter);
  }
  if (track_emb.empty()) {
    return l2Normalized(obs_emb);
  }
  if (track_emb.size() != obs_emb.size()) {
    logger::err(LOG_TAG)
        << "updateEmaEmbedding: embedding dimensions do not match ("
        << track_emb.size() << " vs " << obs_emb.size() << ")";
    return std::unexpected(FeatureError::DimensionMismatch);
  }
  std::vector<float> updated(track_emb.size());
  const float obs_weight = MAX_ALPHA - alpha;
  for (size_t idx = 0U; idx < track_emb.size(); ++idx) {
    updated[idx] = (alpha * track_emb[idx]) + (obs_weight * obs_emb[idx]);
  }
  return l2Normalized(updated);
}

} // namespace feature_extractor
