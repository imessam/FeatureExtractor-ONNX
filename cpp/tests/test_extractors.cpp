#include "detection.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/similarity.hpp"
#include "feature_extractor/utils.hpp"
#include "synthetic_onnx.hpp"

#include <array>
#include <atomic>
#include <filesystem>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using feature_extractor::FeatureConfig;
using feature_extractor::FeatureExtractorFactory;
using feature_extractor::FeatureUtils;
using feature_extractor::PoolingMode;
using feature_extractor::Similarity;

class ExtractorTestSupport {
public:
  [[nodiscard]] static auto testTempDir() -> std::filesystem::path {
    return std::filesystem::temp_directory_path() / "fe_onnx_cpp_tests";
  }

  [[nodiscard]] static auto makeSolidImage(int height, int width,
                                           cv::Scalar bgr) -> cv::Mat {
    return cv::Mat(height, width, CV_8UC3, bgr);
  }

  [[nodiscard]] static auto makeConfig(const std::string &backend,
                                       const std::string &model_path,
                                       int max_batch = 32,
                                       const std::string &pooling = "none")
      -> FeatureConfig {
    FeatureConfig cfg;
    (void)cfg.setBackend(backend);
    cfg.params["model_path"] = model_path;
    cfg.params["device"] = "cpu";
    cfg.params["provider"] = "cpu";
    cfg.params["max_batch_size"] = std::to_string(max_batch);
    cfg.params["pooling"] = pooling;
    cfg.params["l2_normalize"] = "true";
    return cfg;
  }
};

TEST(ExtractorsTest, AllFourBackendsDynamicFp32AndFp16) {
  const auto dir = ExtractorTestSupport::testTempDir();
  const auto model_fp32 = fe_test::writeSyntheticOnnx(
      dir / "dyn_fp32.onnx", 14, 14, true, false, "Flatten", {3 * 14 * 14});
  const auto model_fp16 = fe_test::writeSyntheticOnnx(
      dir / "dyn_fp16.onnx", 14, 14, true, true, "Identity", {3, 14, 14});

  const std::vector<cv::Mat> imgs{
      ExtractorTestSupport::makeSolidImage(32, 32, cv::Scalar(10, 50, 200)),
      ExtractorTestSupport::makeSolidImage(32, 32, cv::Scalar(200, 50, 10)),
  };

  for (const std::string backend : {"dinov2", "osnet", "clip", "generic"}) {
    auto ext32 = FeatureExtractorFactory::create(
        ExtractorTestSupport::makeConfig(backend, model_fp32));
    ASSERT_TRUE(ext32.has_value());
    EXPECT_EQ((*ext32)->backendName(), backend);
    const auto res32 = (*ext32)->extract(imgs);
    ASSERT_TRUE(res32.has_value());
    ASSERT_EQ(res32->features.size(), 2U);
    EXPECT_TRUE(res32->features[0].valid);
    EXPECT_EQ(res32->features[0].data.size(), static_cast<size_t>(3 * 14 * 14));
    const auto sim32 = Similarity::cosineSimilarity(res32->features[0].data,
                                                    res32->features[1].data);
    ASSERT_TRUE(sim32.has_value());
    EXPECT_LT(*sim32, 0.99F);

    auto ext16 = FeatureExtractorFactory::create(
        ExtractorTestSupport::makeConfig(backend, model_fp16));
    ASSERT_TRUE(ext16.has_value());
    const auto res16 = (*ext16)->extract(imgs);
    ASSERT_TRUE(res16.has_value());
    ASSERT_EQ(res16->features.size(), 2U);
    EXPECT_TRUE(res16->features[0].valid);
    EXPECT_EQ(res16->features[0].data.size(), 3U);
  }
}

TEST(ExtractorsTest, StaticBatchOneAndChunking) {
  const auto dir = ExtractorTestSupport::testTempDir();
  const auto static_model = fe_test::writeSyntheticOnnx(
      dir / "static_bs1.onnx", 14, 14, false, false, "Identity", {3, 14, 14});
  auto ext = FeatureExtractorFactory::create(
      ExtractorTestSupport::makeConfig("generic", static_model, 2));
  ASSERT_TRUE(ext.has_value());

  std::vector<cv::Mat> imgs;
  for (int idx = 0; idx < 5; ++idx) {
    imgs.push_back(ExtractorTestSupport::makeSolidImage(
        24, 24, cv::Scalar(idx * 40, 80, 120)));
  }

  const auto res = (*ext)->extract(imgs);
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(res->features.size(), 5U);
  for (const auto &feat : res->features) {
    ASSERT_TRUE(feat.valid);
    EXPECT_EQ(feat.data.size(), 3U);
  }
}

TEST(ExtractorsTest, PoolingModesAndMaskMeanIgnoreBackground) {
  const std::array<int, 3> dims{1, 5, 2};
  cv::Mat seq(3, dims.data(), CV_32F, cv::Scalar(0.0F));
  auto *ptr = static_cast<float *>(static_cast<void *>(seq.data));
  ptr[0] = 10.0F;
  ptr[1] = 0.0F;
  ptr[2] = 0.0F;
  ptr[3] = 5.0F;
  ptr[4] = 0.0F;
  ptr[5] = 5.0F;
  ptr[6] = 100.0F;
  ptr[7] = 0.0F;
  ptr[8] = 100.0F;
  ptr[9] = 0.0F;

  const detectiondata::Mask empty_mask;
  const auto cls = FeatureUtils::poolSequenceTokens(seq, 0, PoolingMode::CLS, 1,
                                                    2, 2, empty_mask);
  ASSERT_TRUE(cls.has_value());
  ASSERT_EQ(cls->size(), 2U);
  EXPECT_FLOAT_EQ((*cls)[0], 10.0F);
  EXPECT_FLOAT_EQ((*cls)[1], 0.0F);

  const auto mean = FeatureUtils::poolSequenceTokens(seq, 0, PoolingMode::MEAN,
                                                     1, 2, 2, empty_mask);
  ASSERT_TRUE(mean.has_value());
  ASSERT_EQ(mean->size(), 2U);
  EXPECT_FLOAT_EQ((*mean)[0], 50.0F);
  EXPECT_FLOAT_EQ((*mean)[1], 2.5F);

  const auto both = FeatureUtils::poolSequenceTokens(
      seq, 0, PoolingMode::CLS_AND_MEAN, 1, 2, 2, empty_mask);
  ASSERT_TRUE(both.has_value());
  ASSERT_EQ(both->size(), 4U);
  EXPECT_FLOAT_EQ((*both)[0], 10.0F);
  EXPECT_FLOAT_EQ((*both)[2], 50.0F);

  detectiondata::Mask top_mask;
  top_mask.width = 2;
  top_mask.height = 2;
  top_mask.data = {255, 255, 0, 0};
  const auto masked = FeatureUtils::poolSequenceTokens(
      seq, 0, PoolingMode::MASK_MEAN, 1, 2, 2, top_mask);
  ASSERT_TRUE(masked.has_value());
  ASSERT_EQ(masked->size(), 2U);
  EXPECT_FLOAT_EQ((*masked)[0], 0.0F);
  EXPECT_FLOAT_EQ((*masked)[1], 5.0F);
}

TEST(ExtractorsTest, ExtractFromDetectionsPreservesAlignmentAndMinBox) {
  const auto dir = ExtractorTestSupport::testTempDir();
  const auto model = fe_test::writeSyntheticOnnx(
      dir / "det_align.onnx", 14, 14, true, false, "Identity", {3, 14, 14});
  auto ext = FeatureExtractorFactory::create(
      ExtractorTestSupport::makeConfig("osnet", model));
  ASSERT_TRUE(ext.has_value());

  const cv::Mat frame =
      ExtractorTestSupport::makeSolidImage(100, 100, cv::Scalar(40, 120, 200));
  detectiondata::Detection big;
  big.box = detectiondata::BoundingBox(10, 10, 40, 40);
  detectiondata::Detection tiny;
  tiny.box = detectiondata::BoundingBox(5, 5, 4, 4);

  const auto res = (*ext)->extractFromDetections(frame, {big, tiny, big});
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(res->features.size(), 3U);
  EXPECT_TRUE(res->features[0].valid);
  EXPECT_FALSE(res->features[1].valid);
  EXPECT_TRUE(res->features[2].valid);
  const auto sim = Similarity::cosineSimilarity(res->features[0].data,
                                                res->features[2].data);
  ASSERT_TRUE(sim.has_value());
  EXPECT_NEAR(*sim, 1.0F, 1.0e-5F);
}

TEST(ExtractorsTest, MultiThreadSafety) {
  const auto dir = ExtractorTestSupport::testTempDir();
  const auto model = fe_test::writeSyntheticOnnx(
      dir / "mt.onnx", 14, 14, true, false, "Identity", {3, 14, 14});
  auto ext = FeatureExtractorFactory::create(
      ExtractorTestSupport::makeConfig("dinov2", model));
  ASSERT_TRUE(ext.has_value());
  const cv::Mat img =
      ExtractorTestSupport::makeSolidImage(28, 28, cv::Scalar(50, 100, 150));

  std::vector<std::thread> threads;
  std::atomic<int> passed{0};
  for (int idx = 0; idx < 4; ++idx) {
    threads.emplace_back([&]() {
      const auto res = (*ext)->extract(img);
      if (res && res->feature.valid && res->feature.data.size() == 3U) {
        passed.fetch_add(1);
      }
    });
  }
  for (auto &thr : threads) {
    thr.join();
  }
  EXPECT_EQ(passed.load(), 4);
}

TEST(ExtractorsTest, RealModelsViaEnvBackend) {
  const std::filesystem::path root(FE_XSTR(SOURCE_ROOT_FEATURE_EXTRACTOR));
  const auto dinov2_path = root / "models" / "onnx" / "dinov2_vits14_reg.onnx";
  const auto generic_path =
      root / "models" / "onnx" / "mobilenetv3_small_100.onnx";
  if (!std::filesystem::exists(dinov2_path)) {
    GTEST_SKIP() << "Real DINOv2 model not exported at " << dinov2_path;
  }

  const cv::Mat img = cv::imread((root / "assets" / "drone_street.jpg").string());
  ASSERT_FALSE(img.empty());

  auto dinov2 = FeatureExtractorFactory::createFromEnv("dinov2");
  ASSERT_TRUE(dinov2.has_value());
  EXPECT_EQ((*dinov2)->backendName(), "dinov2");
  const auto res_d = (*dinov2)->extract(img);
  ASSERT_TRUE(res_d.has_value());
  ASSERT_TRUE(res_d->feature.valid);
  EXPECT_GT(res_d->feature.data.size(), 100U);
  const auto self_sim =
      Similarity::cosineSimilarity(res_d->feature.data, res_d->feature.data);
  ASSERT_TRUE(self_sim.has_value());
  EXPECT_NEAR(*self_sim, 1.0F, 1.0e-5F);

  if (std::filesystem::exists(generic_path)) {
    auto generic = FeatureExtractorFactory::create(
        ExtractorTestSupport::makeConfig("generic", generic_path.string()));
    ASSERT_TRUE(generic.has_value());
    const auto res_g = (*generic)->extract(img);
    ASSERT_TRUE(res_g.has_value());
    ASSERT_TRUE(res_g->feature.valid);
    EXPECT_GT(res_g->feature.data.size(), 100U);
  }
}
