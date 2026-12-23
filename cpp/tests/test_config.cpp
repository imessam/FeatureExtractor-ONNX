#include "config_loader.h"
#include "feature_extractor/feature_config.hpp"

#include <gtest/gtest.h>

using feature_extractor::FeatureConfig;
using feature_extractor::PoolingMode;
using feature_extractor::Provider;
using feature_extractor::ResizeMode;

TEST(FeatureConfigTest, ValidatesDefaultsAndParsesCsv) {
  FeatureConfig cfg;
  EXPECT_THROW(cfg.validate(), std::invalid_argument);

  cfg.params["model_path"] = "dummy.onnx";
  cfg.params["device"] = "CPU";
  cfg.params["provider"] = "cpu";
  cfg.params["resize_mode"] = "center_crop";
  cfg.params["pooling"] = "mask_mean";
  cfg.params["mean"] = "0.5, 0.5, 0.5";
  cfg.params["std"] = "0.25, 0.25, 0.25";
  EXPECT_NO_THROW(cfg.validate());

  EXPECT_EQ(cfg.device(), "cpu");
  EXPECT_EQ(cfg.provider(), Provider::CPU);
  EXPECT_EQ(cfg.resizeMode(), ResizeMode::CENTER_CROP);
  EXPECT_EQ(cfg.poolingMode(), PoolingMode::MASK_MEAN);
  EXPECT_TRUE(cfg.l2Normalize());

  const auto mean = cfg.parseFloat3("mean", {0.0F, 0.0F, 0.0F});
  EXPECT_FLOAT_EQ(mean[0], 0.5F);
  EXPECT_FLOAT_EQ(mean[1], 0.5F);
  EXPECT_FLOAT_EQ(mean[2], 0.5F);
}

TEST(FeatureConfigTest, RejectsInvalidValues) {
  FeatureConfig cfg;
  cfg.params["model_path"] = "dummy.onnx";

  cfg.params["device"] = "tpu";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);

  cfg.params["device"] = "cpu";
  cfg.params["std"] = "0.2, 0.0, 0.2";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);

  cfg.params["std"] = "0.2, 0.2";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);

  cfg.params["std"] = "0.2, 0.2, 0.2";
  cfg.params["max_batch_size"] = "0";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
}

TEST(FeatureConfigTest, LoadsYamlAndExtraParams) {
  FeatureConfig cfg;
  const std::string yaml_path =
      std::string(FE_XSTR(SOURCE_ROOT_FEATURE_EXTRACTOR)) +
      "/configs/config_dinov2.yaml";
  ConfigLoader::loadFromYamlFile(cfg, yaml_path);
  EXPECT_NO_THROW(cfg.validate());
  EXPECT_EQ(cfg.extraParam("patch_size"), "14");
  EXPECT_EQ(cfg.extraParam("num_prefix_tokens"), "5");
}
