#include "feature_extractor/similarity.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

using namespace feature_extractor;

TEST(SimilarityTest, L2NormalizeAndCosine) {
  std::vector<float> vec{3.0F, 4.0F};
  l2Normalize(vec);
  EXPECT_NEAR(vec[0], 0.6F, 1.0e-5F);
  EXPECT_NEAR(vec[1], 0.8F, 1.0e-5F);

  std::vector<float> ortho{-4.0F, 3.0F};
  EXPECT_NEAR(cosineSimilarity(vec, vec), 1.0F, 1.0e-5F);
  EXPECT_NEAR(cosineSimilarity(vec, ortho), 0.0F, 1.0e-5F);
  EXPECT_NEAR(cosineDistance(vec, ortho), 1.0F, 1.0e-5F);

  std::vector<float> zero{0.0F, 0.0F};
  l2Normalize(zero);
  EXPECT_FLOAT_EQ(zero[0], 0.0F);
  EXPECT_FLOAT_EQ(cosineSimilarity(vec, zero), 0.0F);
}

TEST(SimilarityTest, DistanceMatrixRespectsInvalidFlag) {
  FeatureVector valid_a{{1.0F, 0.0F}, true};
  FeatureVector invalid{{}, false};
  FeatureVector valid_b{{0.0F, 1.0F}, true};

  const cv::Mat mat =
      computeCosineDistanceMatrix({valid_a, invalid}, {valid_a, valid_b}, 2.0F);
  ASSERT_EQ(mat.rows, 2);
  ASSERT_EQ(mat.cols, 2);
  EXPECT_NEAR(mat.at<float>(0, 0), 0.0F, 1.0e-5F);
  EXPECT_NEAR(mat.at<float>(0, 1), 1.0F, 1.0e-5F);
  EXPECT_FLOAT_EQ(mat.at<float>(1, 0), 2.0F);
  EXPECT_FLOAT_EQ(mat.at<float>(1, 1), 2.0F);
}

TEST(SimilarityTest, EmaUpdateStaysUnitNorm) {
  std::vector<float> track;
  updateEmaEmbedding(track, std::vector<float>{1.0F, 0.0F}, 0.9F);
  EXPECT_NEAR(track[0], 1.0F, 1.0e-5F);

  updateEmaEmbedding(track, std::vector<float>{0.0F, 1.0F}, 0.5F);
  const float norm =
      std::sqrt((track[0] * track[0]) + (track[1] * track[1]));
  EXPECT_NEAR(norm, 1.0F, 1.0e-5F);
  EXPECT_NEAR(track[0], track[1], 1.0e-5F);
}
