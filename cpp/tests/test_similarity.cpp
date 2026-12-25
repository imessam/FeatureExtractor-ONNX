#include "feature_extractor/similarity.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

using feature_extractor::FeatureError;
using feature_extractor::FeatureVector;
using feature_extractor::Similarity;

TEST(SimilarityTest, L2NormalizeAndCosine) {
  const std::vector<float> raw{3.0F, 4.0F};
  const auto vec = Similarity::l2Normalized(raw);
  EXPECT_NEAR(vec[0], 0.6F, 1.0e-5F);
  EXPECT_NEAR(vec[1], 0.8F, 1.0e-5F);

  const std::vector<float> ortho{-4.0F, 3.0F};
  const auto self_sim = Similarity::cosineSimilarity(vec, vec);
  ASSERT_TRUE(self_sim.has_value());
  EXPECT_NEAR(*self_sim, 1.0F, 1.0e-5F);

  const auto ortho_sim = Similarity::cosineSimilarity(vec, ortho);
  ASSERT_TRUE(ortho_sim.has_value());
  EXPECT_NEAR(*ortho_sim, 0.0F, 1.0e-5F);

  const auto ortho_dist = Similarity::cosineDistance(vec, ortho);
  ASSERT_TRUE(ortho_dist.has_value());
  EXPECT_NEAR(*ortho_dist, 1.0F, 1.0e-5F);

  const std::vector<float> zero = Similarity::l2Normalized(
      std::vector<float>{0.0F, 0.0F});
  EXPECT_FLOAT_EQ(zero[0], 0.0F);
  const auto zero_sim = Similarity::cosineSimilarity(vec, zero);
  ASSERT_TRUE(zero_sim.has_value());
  EXPECT_FLOAT_EQ(*zero_sim, 0.0F);

  const std::vector<float> short_vec{1.0F};
  const auto mismatch = Similarity::cosineSimilarity(vec, short_vec);
  EXPECT_FALSE(mismatch.has_value());
  EXPECT_EQ(mismatch.error(), FeatureError::DimensionMismatch);
}

TEST(SimilarityTest, DistanceMatrixRespectsInvalidFlag) {
  const FeatureVector valid_a{{1.0F, 0.0F}, true};
  const FeatureVector invalid{{}, false};
  const FeatureVector valid_b{{0.0F, 1.0F}, true};

  const auto mat_res = Similarity::computeCosineDistanceMatrix(
      {valid_a, invalid}, {valid_a, valid_b}, 2.0F);
  ASSERT_TRUE(mat_res.has_value());
  const cv::Mat &mat = *mat_res;
  ASSERT_EQ(mat.rows, 2);
  ASSERT_EQ(mat.cols, 2);
  EXPECT_NEAR(mat.at<float>(0, 0), 0.0F, 1.0e-5F);
  EXPECT_NEAR(mat.at<float>(0, 1), 1.0F, 1.0e-5F);
  EXPECT_FLOAT_EQ(mat.at<float>(1, 0), 2.0F);
  EXPECT_FLOAT_EQ(mat.at<float>(1, 1), 2.0F);
}

TEST(SimilarityTest, EmaUpdateStaysUnitNorm) {
  const auto first = Similarity::updateEmaEmbedding(
      {}, std::vector<float>{1.0F, 0.0F}, 0.9F);
  ASSERT_TRUE(first.has_value());
  EXPECT_NEAR((*first)[0], 1.0F, 1.0e-5F);

  const auto second = Similarity::updateEmaEmbedding(
      *first, std::vector<float>{0.0F, 1.0F}, 0.5F);
  ASSERT_TRUE(second.has_value());
  const float norm =
      std::sqrt(((*second)[0] * (*second)[0]) + ((*second)[1] * (*second)[1]));
  EXPECT_NEAR(norm, 1.0F, 1.0e-5F);
  EXPECT_NEAR((*second)[0], (*second)[1], 1.0e-5F);
}
