#include "feature_extractor/similarity.hpp"

#include <cmath>
#include <stdexcept>

namespace feature_extractor {

namespace {

class SimilarityDetail {
public:
  static void l2Normalize(std::vector<float> &vec) {
    double sum_sq = 0.0;
    for (float val : vec) {
      sum_sq += static_cast<double>(val) * static_cast<double>(val);
    }
    const auto norm = static_cast<float>(std::sqrt(sum_sq));
    if (norm <= NORM_EPSILON) {
      return;
    }
    for (float &val : vec) {
      val /= norm;
    }
  }

  [[nodiscard]] static auto cosineSimilarity(std::span<const float> lhs,
                                             std::span<const float> rhs)
      -> float {
    if (lhs.size() != rhs.size()) {
      throw std::invalid_argument(
          "cosineSimilarity: embedding dimensions do not match");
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

  [[nodiscard]] static auto cosineDistance(std::span<const float> lhs,
                                           std::span<const float> rhs)
      -> float {
    return MAX_SIMILARITY - cosineSimilarity(lhs, rhs);
  }

  [[nodiscard]] static auto
  computeCosineDistanceMatrix(const std::vector<FeatureVector> &rows,
                              const std::vector<FeatureVector> &cols,
                              float invalid_cost) -> cv::Mat {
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
        matrix.at<float>(static_cast<int>(row_idx), static_cast<int>(col_idx)) =
            cosineDistance(row_feat.data, col_feat.data);
      }
    }
    return matrix;
  }

  static void updateEmaEmbedding(std::vector<float> &track_emb,
                                 std::span<const float> obs_emb, float alpha) {
    if (obs_emb.empty()) {
      return;
    }
    if (alpha < MIN_ALPHA || alpha > MAX_ALPHA) {
      throw std::invalid_argument(
          "updateEmaEmbedding: alpha must be within [0.0, 1.0]");
    }
    if (track_emb.empty()) {
      track_emb.assign(obs_emb.begin(), obs_emb.end());
      l2Normalize(track_emb);
      return;
    }
    if (track_emb.size() != obs_emb.size()) {
      throw std::invalid_argument(
          "updateEmaEmbedding: embedding dimensions do not match");
    }
    const float obs_weight = MAX_ALPHA - alpha;
    for (size_t idx = 0U; idx < track_emb.size(); ++idx) {
      track_emb[idx] = (alpha * track_emb[idx]) + (obs_weight * obs_emb[idx]);
    }
    l2Normalize(track_emb);
  }

private:
  static constexpr float NORM_EPSILON = 1.0e-12F;
  static constexpr float MIN_ALPHA = 0.0F;
  static constexpr float MAX_ALPHA = 1.0F;
  static constexpr float MAX_SIMILARITY = 1.0F;
  static constexpr float MIN_SIMILARITY = -1.0F;
};

} // namespace

void l2Normalize(std::vector<float> &vec) {
  SimilarityDetail::l2Normalize(vec);
}

auto cosineSimilarity(std::span<const float> lhs, std::span<const float> rhs)
    -> float {
  return SimilarityDetail::cosineSimilarity(lhs, rhs);
}

auto cosineDistance(std::span<const float> lhs, std::span<const float> rhs)
    -> float {
  return SimilarityDetail::cosineDistance(lhs, rhs);
}

auto computeCosineDistanceMatrix(const std::vector<FeatureVector> &rows,
                                 const std::vector<FeatureVector> &cols,
                                 float invalid_cost) -> cv::Mat {
  return SimilarityDetail::computeCosineDistanceMatrix(rows, cols,
                                                       invalid_cost);
}

void updateEmaEmbedding(std::vector<float> &track_emb,
                        std::span<const float> obs_emb, float alpha) {
  SimilarityDetail::updateEmaEmbedding(track_emb, obs_emb, alpha);
}

} // namespace feature_extractor
