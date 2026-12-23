#include "detection.h"
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/similarity.hpp"
#include "feature_extractor/utils.hpp"
#include "synthetic_onnx.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using namespace feature_extractor;

namespace {

auto testTempDir() -> std::filesystem::path {
  return std::filesystem::temp_directory_path() / "fe_onnx_cpp_tests";
}

auto makeSolidImage(int height, int width, cv::Scalar bgr) -> cv::Mat {
  return cv::Mat(height, width, CV_8UC3, bgr);
}

auto makeConfig(const std::string &backend, const std::string &model_path,
                int max_batch = 32, const std::string &pooling = "none")
    -> FeatureConfig {
  FeatureConfig cfg;
  cfg.setBackend(backend);
  cfg.params["model_path"] = model_path;
  cfg.params["device"] = "cpu";
  cfg.params["provider"] = "cpu";
  cfg.params["max_batch_size"] = std::to_string(max_batch);
  cfg.params["pooling"] = pooling;
  cfg.params["l2_normalize"] = "true";
  return cfg;
}

} // namespace

TEST(ExtractorsTest, AllFourBackendsDynamicFp32AndFp16) {
  const auto dir = testTempDir();
  const auto model_fp32 = fe_test::writeSyntheticOnnx(
      dir / "dyn_fp32.onnx", 14, 14, true, false, "Flatten", {3 * 14 * 14});
  const auto model_fp16 = fe_test::writeSyntheticOnnx(
      dir / "dyn_fp16.onnx", 14, 14, true, true, "Identity", {3, 14, 14});

  const std::vector<cv::Mat> imgs{
      makeSolidImage(32, 32, cv::Scalar(10, 50, 200)),
      makeSolidImage(32, 32, cv::Scalar(200, 50, 10)),
  };

  for (const std::string backend : {"dinov2", "osnet", "clip", "generic"}) {
    auto ext32 = FeatureExtractorFactory::create(makeConfig(backend, model_fp32));
    EXPECT_EQ(ext32->backendName(), backend);
    std::vector<FeatureVector> feats32;
    Timings timings32;
    ext32->extract(imgs, feats32, timings32);
    ASSERT_EQ(feats32.size(), 2U);
    EXPECT_TRUE(feats32[0].valid);
    EXPECT_EQ(feats32[0].data.size(), static_cast<size_t>(3 * 14 * 14));
    EXPECT_LT(cosineSimilarity(feats32[0].data, feats32[1].data), 0.99F);

    auto ext16 = FeatureExtractorFactory::create(makeConfig(backend, model_fp16));
    std::vector<FeatureVector> feats16;
    Timings timings16;
    ext16->extract(imgs, feats16, timings16);
    ASSERT_EQ(feats16.size(), 2U);
    EXPECT_TRUE(feats16[0].valid);
    // 4D identity output global-average-pooled to 3 channels.
    EXPECT_EQ(feats16[0].data.size(), 3U);
  }
}

TEST(ExtractorsTest, StaticBatchOneAndChunking) {
  const auto dir = testTempDir();
  const auto static_model = fe_test::writeSyntheticOnnx(
      dir / "static_bs1.onnx", 14, 14, false, false, "Identity", {3, 14, 14});
  auto ext =
      FeatureExtractorFactory::create(makeConfig("generic", static_model, 2));

  std::vector<cv::Mat> imgs;
  for (int idx = 0; idx < 5; ++idx) {
    imgs.push_back(makeSolidImage(24, 24, cv::Scalar(idx * 40, 80, 120)));
  }

  std::vector<FeatureVector> feats;
  Timings timings;
  ext->extract(imgs, feats, timings);
  ASSERT_EQ(feats.size(), 5U);
  for (const auto &feat : feats) {
    ASSERT_TRUE(feat.valid);
    EXPECT_EQ(feat.data.size(), 3U);
  }
}

TEST(ExtractorsTest, PoolingModesAndMaskMeanIgnoreBackground) {
  // Construct [1, 5, 2]: 1 CLS token + 4 patch tokens (2x2 grid).
  // CLS = (10, 0), patches 0..1 (top half, masked IN) = (0, 5),
  // patches 2..3 (bottom half, masked OUT) = (100, 0).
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

  detectiondata::Mask empty_mask;
  const auto cls = poolSequenceTokens(seq, 0, PoolingMode::CLS, 1, 2, 2, empty_mask);
  ASSERT_EQ(cls.size(), 2U);
  EXPECT_FLOAT_EQ(cls[0], 10.0F);
  EXPECT_FLOAT_EQ(cls[1], 0.0F);

  const auto mean = poolSequenceTokens(seq, 0, PoolingMode::MEAN, 1, 2, 2, empty_mask);
  ASSERT_EQ(mean.size(), 2U);
  EXPECT_FLOAT_EQ(mean[0], 50.0F);
  EXPECT_FLOAT_EQ(mean[1], 2.5F);

  const auto both =
      poolSequenceTokens(seq, 0, PoolingMode::CLS_AND_MEAN, 1, 2, 2, empty_mask);
  ASSERT_EQ(both.size(), 4U);
  EXPECT_FLOAT_EQ(both[0], 10.0F);
  EXPECT_FLOAT_EQ(both[2], 50.0F);

  detectiondata::Mask top_mask;
  top_mask.width = 2;
  top_mask.height = 2;
  top_mask.data = {255, 255, 0, 0};
  const auto masked =
      poolSequenceTokens(seq, 0, PoolingMode::MASK_MEAN, 1, 2, 2, top_mask);
  ASSERT_EQ(masked.size(), 2U);
  EXPECT_FLOAT_EQ(masked[0], 0.0F);
  EXPECT_FLOAT_EQ(masked[1], 5.0F);
}

TEST(ExtractorsTest, ExtractFromDetectionsPreservesAlignmentAndMinBox) {
  const auto dir = testTempDir();
  const auto model = fe_test::writeSyntheticOnnx(
      dir / "det_align.onnx", 14, 14, true, false, "Identity", {3, 14, 14});
  auto ext = FeatureExtractorFactory::create(makeConfig("osnet", model));

  cv::Mat frame = makeSolidImage(100, 100, cv::Scalar(40, 120, 200));
  detectiondata::Detection big;
  big.box = detectiondata::BoundingBox(10, 10, 40, 40);
  detectiondata::Detection tiny;
  tiny.box = detectiondata::BoundingBox(5, 5, 4, 4);

  std::vector<FeatureVector> feats;
  Timings timings;
  ext->extractFromDetections(frame, {big, tiny, big}, feats, timings);
  ASSERT_EQ(feats.size(), 3U);
  EXPECT_TRUE(feats[0].valid);
  EXPECT_FALSE(feats[1].valid);
  EXPECT_TRUE(feats[2].valid);
  EXPECT_NEAR(cosineSimilarity(feats[0].data, feats[2].data), 1.0F, 1.0e-5F);
}

TEST(ExtractorsTest, MultiThreadSafety) {
  const auto dir = testTempDir();
  const auto model = fe_test::writeSyntheticOnnx(
      dir / "mt.onnx", 14, 14, true, false, "Identity", {3, 14, 14});
  auto ext = FeatureExtractorFactory::create(makeConfig("dinov2", model));
  const cv::Mat img = makeSolidImage(28, 28, cv::Scalar(50, 100, 150));

  std::vector<std::thread> threads;
  std::atomic<int> passed{0};
  for (int idx = 0; idx < 4; ++idx) {
    threads.emplace_back([&]() {
      FeatureVector feat;
      Timings timings;
      ext->extract(img, feat, timings);
      if (feat.valid && feat.data.size() == 3U) {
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
  const auto generic_path = root / "models" / "onnx" / "mobilenetv3_small_100.onnx";
  if (!std::filesystem::exists(dinov2_path)) {
    GTEST_SKIP() << "Real DINOv2 model not exported at " << dinov2_path;
  }

  cv::Mat img = cv::imread((root / "assets" / "drone_street.jpg").string());
  ASSERT_FALSE(img.empty());

  auto dinov2 = FeatureExtractorFactory::createFromEnv("dinov2");
  EXPECT_EQ(dinov2->backendName(), "dinov2");
  FeatureVector feat_d;
  Timings timings_d;
  dinov2->extract(img, feat_d, timings_d);
  ASSERT_TRUE(feat_d.valid);
  EXPECT_GT(feat_d.data.size(), 100U);
  EXPECT_NEAR(cosineSimilarity(feat_d.data, feat_d.data), 1.0F, 1.0e-5F);

  if (std::filesystem::exists(generic_path)) {
    auto generic = FeatureExtractorFactory::create(
        makeConfig("generic", generic_path.string()));
    FeatureVector feat_g;
    Timings timings_g;
    generic->extract(img, feat_g, timings_g);
    ASSERT_TRUE(feat_g.valid);
    EXPECT_GT(feat_g.data.size(), 100U);
  }
}
