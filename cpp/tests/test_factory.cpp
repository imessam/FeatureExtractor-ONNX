#include "feature_extractor/extractor_factory.hpp"

#include <algorithm>
#include <gtest/gtest.h>

using feature_extractor::FeatureError;
using feature_extractor::FeatureExtractorFactory;

TEST(FactoryTest, BuiltinBackendsAreRegistered) {
  const auto backends = FeatureExtractorFactory::registeredBackends();
  for (const char *name : {"dinov2", "osnet", "clip", "generic"}) {
    EXPECT_NE(std::find(backends.begin(), backends.end(), std::string(name)),
              backends.end());
  }
}

TEST(FactoryTest, UnknownBackendReturnsError) {
  const auto res = FeatureExtractorFactory::createFromEnv("does_not_exist");
  EXPECT_FALSE(res.has_value());
  EXPECT_EQ(res.error(), FeatureError::UnknownBackend);
}
