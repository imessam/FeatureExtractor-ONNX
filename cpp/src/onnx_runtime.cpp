#include "feature_extractor/onnx_runtime.hpp"

#include "feature_extractor/logger.hpp"
#include "feature_extractor/utils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace feature_extractor {

namespace {

class OnnxDetail {
public:
  [[nodiscard]] static auto matFromFp16Output(const Ort::Value &out_val,
                                              const std::vector<int64_t> &shape)
      -> cv::Mat {
    const size_t total = elementCountFromShape(shape);
    std::vector<uint16_t> fp16_data(total);
    const void *raw_src = out_val.GetTensorRawData();
    std::memcpy(fp16_data.data(), raw_src,
                total * static_cast<size_t>(FP16_BYTES));

    cv::Mat fp16_mat(1, static_cast<int>(total), CV_16S, fp16_data.data());
    cv::Mat flat_f32;
    cv::convertFp16(fp16_mat, flat_f32);

    std::vector<int> sizes;
    sizes.reserve(shape.size());
    for (int64_t dim : shape) {
      sizes.push_back(static_cast<int>(dim));
    }
    cv::Mat result(static_cast<int>(sizes.size()), sizes.data(), CV_32F);
    std::memcpy(result.data, flat_f32.data, total * sizeof(float));
    return result;
  }

  [[nodiscard]] static auto elementCountFromShape(
      const std::vector<int64_t> &shape) -> size_t {
    size_t total = 1U;
    for (int64_t dim : shape) {
      if (dim <= 0) {
        throw std::runtime_error(
            "OnnxRuntimeSession: dynamic or invalid output dimension");
      }
      total *= static_cast<size_t>(dim);
    }
    return total;
  }

private:
  static constexpr int FP16_BYTES = 2;
};

auto sharedEnv() -> Ort::Env & {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "FeatureExtractorONNX");
  return env;
}

auto toLower(std::string_view input) -> std::string {
  std::string out(input);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char chr) {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

void releaseTrtOptions(OrtTensorRTProviderOptionsV2 *opts) {
  if (opts != nullptr) {
    Ort::GetApi().ReleaseTensorRTProviderOptions(opts);
  }
}

auto formatShapeSpec(const std::string &input_name, int batch_size,
                     int channels, int height, int width) -> std::string {
  return input_name + ":" + std::to_string(batch_size) + "x" +
         std::to_string(channels) + "x" + std::to_string(height) + "x" +
         std::to_string(width);
}

auto matFromFloatOutput(const Ort::Value &out_val,
                        const std::vector<int64_t> &shape) -> cv::Mat {
  std::vector<int> sizes;
  sizes.reserve(shape.size());
  for (int64_t dim : shape) {
    sizes.push_back(static_cast<int>(dim));
  }
  cv::Mat result(static_cast<int>(sizes.size()), sizes.data(), CV_32F);
  const size_t total = OnnxDetail::elementCountFromShape(shape);
  const auto *src = out_val.GetTensorData<float>();
  std::memcpy(result.data, src, total * sizeof(float));
  return result;
}

} // namespace

OnnxRuntimeSession::OnnxRuntimeSession(std::string_view model_path,
                                       std::string_view device,
                                       Provider try_provider,
                                       std::string_view trt_cache_path,
                                       TrtProfileConfig trt_profile)
    : memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                              OrtMemTypeDefault)),
      try_provider_(try_provider), trt_cache_path_(trt_cache_path),
      trt_profile_(std::move(trt_profile)) {
  if (!std::filesystem::exists(model_path)) {
    throw std::runtime_error("OnnxRuntimeSession: model not found: " +
                             std::string(model_path));
  }

  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(
      GraphOptimizationLevel::ORT_ENABLE_ALL);

  const auto candidates = getBestProviders(device);
  const std::string model_path_str(model_path);

  bool initialized = false;
  for (const auto &ep_name : candidates) {
    try {
      Ort::SessionOptions attempt_opts;
      attempt_opts.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_ENABLE_ALL);
      if (ep_name == TRT_EP_NAME) {
        appendTensorRtProvider(attempt_opts);
      } else if (ep_name == CUDA_EP_NAME) {
        OrtCUDAProviderOptions cuda_opts{};
        attempt_opts.AppendExecutionProvider_CUDA(cuda_opts);
      }
      session_ = std::make_unique<Ort::Session>(
          sharedEnv(), model_path_str.c_str(), attempt_opts);
      active_provider_ = ep_name;
      initialized = true;
      break;
    } catch (const std::exception &exc) {
      logger::warn(my_name_)
          << "Provider " << ep_name << " failed (" << exc.what()
          << "); trying next provider";
    }
  }

  if (!initialized) {
    session_ = std::make_unique<Ort::Session>(
        sharedEnv(), model_path_str.c_str(), session_options);
    active_provider_ = CPU_EP_NAME;
  }

  cacheModelMetadata();
  logger::info(my_name_) << "Loaded " << model_path_str << " with provider="
                         << active_provider_ << " input=" << input_name_
                         << " shape=" << shape_to_string(input_shape_)
                         << " type=" << tensor_type_to_string(input_type_);
}

auto OnnxRuntimeSession::getBestProviders(std::string_view device) const
    -> std::vector<std::string> {
  const std::string dev_lower = toLower(device);
  if (dev_lower == "cpu" || try_provider_ == Provider::CPU) {
    return {CPU_EP_NAME};
  }

  const auto available = Ort::GetAvailableProviders();
  auto has_provider = [&available](const char *name) {
    return std::find(available.begin(), available.end(), std::string(name)) !=
           available.end();
  };

  std::vector<std::string> selected;
  if (try_provider_ == Provider::CUDA) {
    if (has_provider(CUDA_EP_NAME)) {
      selected.emplace_back(CUDA_EP_NAME);
    }
  } else {
    if (has_provider(TRT_EP_NAME)) {
      selected.emplace_back(TRT_EP_NAME);
    }
    if (has_provider(CUDA_EP_NAME)) {
      selected.emplace_back(CUDA_EP_NAME);
    }
  }
  selected.emplace_back(CPU_EP_NAME);
  return selected;
}

void OnnxRuntimeSession::appendTensorRtProvider(
    Ort::SessionOptions &session_options) const {
  OrtTensorRTProviderOptionsV2 *raw_opts = nullptr;
  Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&raw_opts));
  std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(&releaseTrtOptions)>
      trt_opts(raw_opts, &releaseTrtOptions);

  std::vector<const char *> keys;
  std::vector<const char *> values;

  keys.push_back("trt_fp16_enable");
  values.push_back("1");

  std::string cache_dir;
  if (!trt_cache_path_.empty()) {
    std::filesystem::create_directories(trt_cache_path_);
    cache_dir = trt_cache_path_;
    keys.push_back("trt_engine_cache_enable");
    values.push_back("1");
    keys.push_back("trt_engine_cache_path");
    values.push_back(cache_dir.c_str());
  }

  std::string min_spec;
  std::string opt_spec;
  std::string max_spec;
  if (trt_profile_.height > 0 && trt_profile_.width > 0 &&
      trt_profile_.channels > 0 && !trt_profile_.input_name.empty()) {
    min_spec = formatShapeSpec(trt_profile_.input_name, trt_profile_.min_batch,
                               trt_profile_.channels, trt_profile_.height,
                               trt_profile_.width);
    opt_spec = formatShapeSpec(trt_profile_.input_name, trt_profile_.opt_batch,
                               trt_profile_.channels, trt_profile_.height,
                               trt_profile_.width);
    max_spec = formatShapeSpec(trt_profile_.input_name, trt_profile_.max_batch,
                               trt_profile_.channels, trt_profile_.height,
                               trt_profile_.width);
    keys.push_back("trt_profile_min_shapes");
    values.push_back(min_spec.c_str());
    keys.push_back("trt_profile_opt_shapes");
    values.push_back(opt_spec.c_str());
    keys.push_back("trt_profile_max_shapes");
    values.push_back(max_spec.c_str());
  }

  Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(
      trt_opts.get(), keys.data(), values.data(), keys.size()));
  session_options.AppendExecutionProvider_TensorRT_V2(*trt_opts);
}

void OnnxRuntimeSession::cacheModelMetadata() {
  Ort::AllocatorWithDefaultOptions allocator;

  auto input_name_alloc = session_->GetInputNameAllocated(0U, allocator);
  input_name_ = input_name_alloc.get();

  auto input_type_info = session_->GetInputTypeInfo(0U);
  auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
  input_shape_ = input_tensor_info.GetShape();
  input_type_ = input_tensor_info.GetElementType();

  num_outputs_ = session_->GetOutputCount();
  output_names_.clear();
  output_name_ptrs_.clear();
  output_names_.reserve(num_outputs_);
  output_name_ptrs_.reserve(num_outputs_);

  for (size_t idx = 0U; idx < num_outputs_; ++idx) {
    auto out_name_alloc = session_->GetOutputNameAllocated(idx, allocator);
    output_names_.emplace_back(out_name_alloc.get());
  }
  for (const auto &name : output_names_) {
    output_name_ptrs_.push_back(name.c_str());
  }
}

auto OnnxRuntimeSession::resolveDim(int64_t model_dim, int profile_dim,
                                    int fallback_dim) noexcept -> int {
  if (model_dim > 0) {
    return static_cast<int>(model_dim);
  }
  if (profile_dim > 0) {
    return profile_dim;
  }
  return fallback_dim;
}

auto OnnxRuntimeSession::createInputTensor(float *data_f32,
                                           size_t element_count,
                                           const std::vector<int64_t> &shape,
                                           std::vector<uint16_t> &fp16_buf)
    const -> Ort::Value {
  if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    cv::Mat f32_mat(1, static_cast<int>(element_count), CV_32F, data_f32);
    cv::Mat fp16_mat;
    cv::convertFp16(f32_mat, fp16_mat);
    fp16_buf.resize(element_count);
    std::memcpy(fp16_buf.data(), fp16_mat.data,
                element_count * static_cast<size_t>(FP16_ELEM_SIZE));
    return Ort::Value::CreateTensor(
        memory_info_, static_cast<void *>(fp16_buf.data()),
        element_count * static_cast<size_t>(FP16_ELEM_SIZE), shape.data(),
        shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  }
  return Ort::Value::CreateTensor<float>(memory_info_, data_f32, element_count,
                                         shape.data(), shape.size());
}

void OnnxRuntimeSession::warmup() {
  if (input_shape_.size() != TENSOR_DIMS_4D) {
    return;
  }
  const int channels = resolveDim(input_shape_[CHANNEL_DIM_IDX],
                                  trt_profile_.channels,
                                  DEFAULT_FALLBACK_CHANNELS);
  const int height = resolveDim(input_shape_[HEIGHT_DIM_IDX],
                                trt_profile_.height, DEFAULT_FALLBACK_SIZE);
  const int width = resolveDim(input_shape_[WIDTH_DIM_IDX], trt_profile_.width,
                               DEFAULT_FALLBACK_SIZE);

  const std::array<int, 4> dims{DEFAULT_WARMUP_BATCH, channels, height, width};
  cv::Mat dummy(4, dims.data(), CV_32F, cv::Scalar(0.0F));
  std::vector<cv::Mat> outputs;
  run(dummy, outputs);
}

void OnnxRuntimeSession::run(const cv::Mat &input_data,
                             std::vector<cv::Mat> &outputs) {
  if (input_data.empty() || !input_data.isContinuous() ||
      input_data.type() != CV_32F) {
    throw std::invalid_argument(
        "OnnxRuntimeSession::run: input must be non-empty continuous CV_32F");
  }

  std::vector<int64_t> run_shape;
  run_shape.reserve(static_cast<size_t>(input_data.dims));
  for (int dim_idx = 0; dim_idx < input_data.dims; ++dim_idx) {
    run_shape.push_back(static_cast<int64_t>(input_data.size[dim_idx]));
  }
  const size_t element_count = OnnxDetail::elementCountFromShape(run_shape);

  std::vector<float> mutable_copy(element_count);
  std::memcpy(mutable_copy.data(), input_data.data,
              element_count * sizeof(float));

  std::vector<uint16_t> fp16_buf;
  Ort::Value input_tensor =
      createInputTensor(mutable_copy.data(), element_count, run_shape, fp16_buf);

  const char *in_name_ptr = input_name_.c_str();
  auto out_tensors = session_->Run(Ort::RunOptions{nullptr}, &in_name_ptr,
                                   &input_tensor, 1U, output_name_ptrs_.data(),
                                   output_name_ptrs_.size());

  outputs.clear();
  outputs.reserve(out_tensors.size());
  for (const auto &out_val : out_tensors) {
    auto info = out_val.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    const auto elem_type = info.GetElementType();
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      outputs.push_back(OnnxDetail::matFromFp16Output(out_val, shape));
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      outputs.push_back(matFromFloatOutput(out_val, shape));
    } else {
      throw std::runtime_error(
          std::string("OnnxRuntimeSession::run: unsupported output type: ") +
          tensor_type_to_string(elem_type));
    }
  }
}

auto OnnxRuntimeSession::getInputShape() const -> std::vector<int64_t> {
  return input_shape_;
}

auto OnnxRuntimeSession::getInputName() const -> std::string {
  return input_name_;
}

auto OnnxRuntimeSession::getOutputNames() const
    -> const std::vector<std::string> & {
  return output_names_;
}

auto OnnxRuntimeSession::getActiveProvider() const -> std::string {
  return active_provider_;
}

auto OnnxRuntimeSession::hasStaticBatchOne() const noexcept -> bool {
  return !input_shape_.empty() &&
         input_shape_[BATCH_DIM_IDX] == MIN_STATIC_BATCH;
}

} // namespace feature_extractor
