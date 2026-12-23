#pragma once

#include "feature_extractor/types.hpp"
#include <opencv2/opencv.hpp>
#include <span>
#include <vector>

namespace feature_extractor {

void l2Normalize(std::vector<float> &vec);

[[nodiscard]] auto cosineSimilarity(std::span<const float> lhs,
                                    std::span<const float> rhs) -> float;

[[nodiscard]] auto cosineDistance(std::span<const float> lhs,
                                  std::span<const float> rhs) -> float;

[[nodiscard]] auto
computeCosineDistanceMatrix(const std::vector<FeatureVector> &rows,
                            const std::vector<FeatureVector> &cols,
                            float invalid_cost = 1.0F) -> cv::Mat;

void updateEmaEmbedding(std::vector<float> &track_emb,
                        std::span<const float> obs_emb, float alpha = 0.9F);

} // namespace feature_extractor
