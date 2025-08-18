#include "trt_seg_model.h"
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <yaml-cpp/yaml.h>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <memory>
#include <set>
#include <cfloat>
#include <chrono>
#include <fstream>
#include <array>
#include "preprocess_kernel.cuh"

// 派生实现类
class PureTRTPPSegImpl : public PureTRTPPSeg {
public:
    PureTRTPPSegImpl();
    ~PureTRTPPSegImpl() override;
    
    // 实现基类接口
    bool Init(const PPSegInitParameters& params) override;
    bool Predict(const std::vector<cv::Mat>& input_images, 
                 std::vector<SegmentationResult>& results) override;

private:
    // TensorRT 相关
    std::shared_ptr<nvinfer1::IRuntime> runtime_;
    std::shared_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    
    // CUDA 相关
    cudaStream_t stream_;
    std::vector<void*> bindings_;
    std::vector<size_t> binding_sizes_;
    
    // 模型信息
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<std::vector<int>> input_shapes_;
    std::vector<std::vector<int>> output_shapes_;
    
    // 预处理配置
    std::string config_file_;
    bool disable_normalize_ = false;
    bool disable_permute_ = false;
    bool is_vertical_screen_ = false;
    bool is_contain_resize_op_ = false;
    
    // 预处理参数
    std::vector<float> mean_ = {0.485, 0.456, 0.406};
    std::vector<float> std_ = {0.229, 0.224, 0.225};
    // std::vector<float> mean_ = {0.5, 0.5, 0.5};
    // std::vector<float> std_ = {0.5, 0.5, 0.5};
    int target_width_ = 1024;
    int target_height_ = 1024;
    uint8_t* src_device_data_ = nullptr;
    size_t src_device_data_size_ = 0;
    uint8_t* label_device_data_ = nullptr;
    size_t label_device_data_size_ = 0;
    
    // 内部方法
    bool constructNetwork(std::unique_ptr<nvinfer1::IBuilder>& builder,
                         std::unique_ptr<nvinfer1::INetworkDefinition>& network,
                         std::unique_ptr<nvinfer1::IBuilderConfig>& config,
                         std::unique_ptr<nvonnxparser::IParser>& parser,
                         const std::string& onnx_file_path);
    bool setupIOBindings();
    bool BuildEngineFromOnnx(const std::string& onnx_file_path, 
                           const std::string& engine_file_path);
    bool LoadEngine(const std::string& engine_file_path);
    bool AllocateBindings();
    
    // 前后处理方法
    bool Preprocess(const std::vector<cv::Mat>& input_images,
                   float* gpu_input);
    bool Postprocess(const std::vector<int32_t>& output_data,
                    const std::vector<std::array<int, 2>>& original_shapes,
                    std::vector<SegmentationResult>& results);

    bool Preprocess_cuda(const std::vector<cv::Mat>& input_images,
                             float* gpu_input);
    bool Postprocess_cuda(const int32_t* output_data, int batch_size,
        std::vector<SegmentationResult>& results);
    
    
    // Logger
    class Logger : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override {
            if (severity <= Severity::kWARNING) {
                std::cout << msg << std::endl;
            }
        }
    } logger_;
};

// float norm_std[3] = {0.5, 0.5, 0.5};
// float norm_mean[3] = {0.5, 0.5, 0.5};
float norm_std[3] = {0.229, 0.224, 0.225};
float norm_mean[3] = {0.485, 0.456, 0.406};
CUDAKernel::Norm normalize_ = CUDAKernel::Norm::mean_std(norm_mean, norm_std, 1/255.0f, CUDAKernel::ChannelType::Invert);

using namespace nvinfer1;

PureTRTPPSegImpl::PureTRTPPSegImpl() : stream_(nullptr) {
    // 初始化CUDA流
    cudaError_t cuda_status = cudaStreamCreate(&stream_);
    if (cuda_status != cudaSuccess) {
        std::cerr << "Failed to create CUDA stream: " << cudaGetErrorString(cuda_status) << std::endl;
        stream_ = nullptr;
    }
}

PureTRTPPSegImpl::~PureTRTPPSegImpl() {
    // 按正确的顺序清理资源
    
    // 1. 首先清理执行上下文
    if (context_) {
        context_.reset();
    }
    
    // 2. 清理 CUDA 内存绑定
    for (auto& binding : bindings_) {
        if (binding) {
            cudaFree(binding);
            binding = nullptr;
        }
    }
    bindings_.clear();
    binding_sizes_.clear();
    
    // 3. 清理CUDA流
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    
    // 4. 清理预处理GPU内存
    if (src_device_data_) {
        cudaFree(src_device_data_);
        src_device_data_ = nullptr;
        src_device_data_size_ = 0;
    }
    
    // 5. 清理标签转换GPU内存
    if (label_device_data_) {
        cudaFree(label_device_data_);
        label_device_data_ = nullptr;
        label_device_data_size_ = 0;
    }
    
    // 6. 清理引擎和运行时（按正确顺序）
    if (engine_) {
        engine_.reset();
    }
    
    if (runtime_) {
        runtime_.reset();
    }
    
    // 7. 确保CUDA上下文同步
    cudaDeviceSynchronize();
}

bool PureTRTPPSegImpl::Init(const PPSegInitParameters& params) {
    
    // 检查是否已有序列化的 engine 文件
    std::string engine_file_path = params.model_path;
    size_t pos = engine_file_path.find(".onnx");
    if (pos != std::string::npos) {
        engine_file_path.replace(pos, 5, ".trt");
    }
    if (!engine_file_path.empty()) {
        std::ifstream engine_file(engine_file_path, std::ios::binary);
        if (engine_file.good()) {
            std::cout << "Found existing engine file, loading directly..." << std::endl;
            return LoadEngine(engine_file_path);
        }
    }
    printf("start build engine from onnx file: %s\n", params.model_path.c_str());
    
    // 从 ONNX 构建 engine
    return BuildEngineFromOnnx(params.model_path, engine_file_path);
}



bool PureTRTPPSegImpl::BuildEngineFromOnnx(const std::string& onnx_file_path, 
                                       const std::string& engine_file_path) {
    // 创建 builder - 使用智能指针管理
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(logger_));
    if (!builder) {
        std::cerr << "Failed to create TensorRT builder" << std::endl;
        return false;
    }

    // 创建 network - 使用明确的批处理标志
    const auto explicitBatch = 1U << static_cast<uint32_t>(
        NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(
        builder->createNetworkV2(explicitBatch));
    if (!network) {
        std::cerr << "Failed to create TensorRT network" << std::endl;
        return false;
    }

    // 创建 builder config
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        std::cerr << "Failed to create builder config" << std::endl;
        return false;
    }

    // 创建 ONNX parser
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, logger_));
    if (!parser) {
        std::cerr << "Failed to create ONNX parser" << std::endl;
        return false;
    }

    // 构建网络
    if (!constructNetwork(builder, network, config, parser, onnx_file_path)) {
        std::cerr << "Failed to construct network from ONNX" << std::endl;
        return false;
    }

    // 构建序列化网络
    printf("Building engine from ONNX file: %s\n", onnx_file_path.c_str());
    auto plan = std::unique_ptr<IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::cerr << "Failed to build serialized network" << std::endl;
        return false;
    }

    // 保存 engine 文件
    if (!engine_file_path.empty()) {
        std::ofstream engine_file(engine_file_path, std::ios::binary);
        if (engine_file.good()) {
            engine_file.write(static_cast<const char*>(plan->data()), plan->size());
            engine_file.close();
            std::cout << "Engine saved to: " << engine_file_path << std::endl;
        }
    }

    // 创建 runtime
    runtime_ = std::shared_ptr<IRuntime>(createInferRuntime(logger_));
    if (!runtime_) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }

    // 反序列化 engine
    engine_ = std::shared_ptr<ICudaEngine>(
        runtime_->deserializeCudaEngine(plan->data(), plan->size()));
    if (!engine_) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }

    // 获取输入输出维度信息
    if (!setupIOBindings()) {
        std::cerr << "Failed to setup IO bindings" << std::endl;
        return false;
    }

    return true;
}

bool PureTRTPPSegImpl::constructNetwork(std::unique_ptr<IBuilder>& builder,
                                   std::unique_ptr<INetworkDefinition>& network,
                                   std::unique_ptr<IBuilderConfig>& config,
                                   std::unique_ptr<nvonnxparser::IParser>& parser,
                                   const std::string& onnx_file_path) {
    // 解析 ONNX 文件
    auto parsed = parser->parseFromFile(onnx_file_path.c_str(), 
                                       static_cast<int>(ILogger::Severity::kWARNING));
    if (!parsed) {
        std::cerr << "Failed to parse ONNX file: " << onnx_file_path << std::endl;
        return false;
    }

    // 验证网络是否成功创建
    int nbLayers = network->getNbLayers();
    if (nbLayers == 0) {
        std::cerr << "No layers in the network after parsing ONNX" << std::endl;
        return false;
    }

    // 显式标记网络的输出
    if (network->getNbOutputs() == 0) {
        std::cerr << "No outputs in the network" << std::endl;
        return false;
    }

    auto output = network->getOutput(0);
    if (!output) {
        std::cerr << "Failed to get network output" << std::endl;
        return false;
    }
    
    // 确保输出类型为 INT32
    output->setType(DataType::kINT32);
    std::cout << "Set network output '" << output->getName() 
              << "' type to INT32" << std::endl;

    // 设置内存池限制 (1GB工作空间)
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1024 * 1024 * 1024);

    // 启用FP16精度（如果支持）
    if (builder->platformHasFastFp16()) {
        config->setFlag(BuilderFlag::kFP16);
        std::cout << "FP16 mode enabled" << std::endl;
    }

    // 检查是否有动态输入维度并设置优化配置文件
    bool has_dynamic_shape = false;
    for (int i = 0; i < network->getNbInputs(); ++i) {
        auto input = network->getInput(i);
        auto dims = input->getDimensions();
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] == -1) {
                has_dynamic_shape = true;
                break;
            }
        }
        if (has_dynamic_shape) break;
    }

    // 只有在有动态形状时才设置优化配置文件
    if (has_dynamic_shape && network->getNbInputs() > 0) {
        auto profile = builder->createOptimizationProfile();
        if (!profile) {
            std::cerr << "Failed to create optimization profile" << std::endl;
            return false;
        }

        auto input = network->getInput(0);
        std::string input_name = input->getName();
        auto dims = input->getDimensions();
        
        // 创建新的维度，替换-1为具体值
        Dims min_dims = dims, opt_dims = dims, max_dims = dims;
        
        for (int i = 0; i < dims.nbDims; ++i) {
            if (dims.d[i] == -1) {
                if (i == 0) { // 批处理维度
                    min_dims.d[i] = 1;
                    opt_dims.d[i] = 16;
                    max_dims.d[i] = 32;
                } else if (i >= dims.nbDims - 2) { // 高度和宽度维度
                    min_dims.d[i] = 1024;
                    opt_dims.d[i] = 1024;
                    max_dims.d[i] = 1024;
                } else {
                    min_dims.d[i] = dims.d[i] > 0 ? dims.d[i] : 1;
                    opt_dims.d[i] = dims.d[i] > 0 ? dims.d[i] : 1;
                    max_dims.d[i] = dims.d[i] > 0 ? dims.d[i] : 1;
                }
            }
        }
        
        profile->setDimensions(input_name.c_str(), OptProfileSelector::kMIN, min_dims);
        profile->setDimensions(input_name.c_str(), OptProfileSelector::kOPT, opt_dims);
        profile->setDimensions(input_name.c_str(), OptProfileSelector::kMAX, max_dims);
        
        config->addOptimizationProfile(profile);
        std::cout << "Dynamic shape optimization profile added for input: " << input_name << std::endl;
    }

    return true;
}

bool PureTRTPPSegImpl::setupIOBindings() {
    if (!engine_) {
        std::cerr << "Engine is null" << std::endl;
        return false;
    }

    // 创建执行上下文
    context_ = std::unique_ptr<IExecutionContext>(engine_->createExecutionContext());
    if (!context_) {
        std::cerr << "Failed to create execution context" << std::endl;
        return false;
    }

    // 检查是否有优化配置文件，如果有则设置
    int32_t nbOptimizationProfiles = engine_->getNbOptimizationProfiles();
    std::cout << "Number of optimization profiles: " << nbOptimizationProfiles << std::endl;
    
    if (nbOptimizationProfiles > 0) {
        // 设置优化配置文件索引为0（通常是第一个配置文件）
        if (!context_->setOptimizationProfileAsync(0, 0)) {
            std::cerr << "Failed to set optimization profile 0" << std::endl;
            return false;
        }
        std::cout << "Set optimization profile to index 0" << std::endl;
    }

    // 获取IO张量数量（新API）
    int32_t nbIOTensors = engine_->getNbIOTensors();
    std::cout << "Number of IO tensors: " << nbIOTensors << std::endl;

    // 清理之前的信息
    input_names_.clear();
    output_names_.clear();
    input_shapes_.clear();
    output_shapes_.clear();
    
    // 遍历所有IO张量收集信息
    for (int32_t i = 0; i < nbIOTensors; ++i) {
        const char* tensorName = engine_->getIOTensorName(i);
        TensorIOMode ioMode = engine_->getTensorIOMode(tensorName);
        auto dims = engine_->getTensorShape(tensorName);
        
        std::cout << "Tensor '" << tensorName << "' (";
        std::cout << (ioMode == TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << "): [";
        for (int j = 0; j < dims.nbDims; ++j) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        
        // 对于动态维度的输入，暂时不设置形状，在推理时再设置
        std::vector<int> shape;
        for (int j = 0; j < dims.nbDims; ++j) {
            shape.push_back(dims.d[j]);
        }

        if (ioMode == TensorIOMode::kINPUT) {
            input_names_.push_back(tensorName);
            input_shapes_.push_back(shape);
        } else {
            output_names_.push_back(tensorName);
            output_shapes_.push_back(shape);
        }
    }
    // 对于动态batch，不在这里分配内存，而是在推理时分配
    for (size_t i = 0; i < input_names_.size(); ++i) {
        const char* inputTensorName = input_names_[i].c_str();
        
        // 获取该输入张量的原始形状以了解维度结构
        auto originalDims = engine_->getTensorShape(inputTensorName);
        
        // 创建新的输入维度，保持原有结构但设置具体值
        Dims inputDims = originalDims;
        
        // 对于典型的图像输入：[batch_size, channels, height, width]
        inputDims.d[0] = 32;  // batch size
        // 保持通道数不变，通常是3
        if (inputDims.d[1] == -1) inputDims.d[1] = 3;
        // 设置高度和宽度
        if (inputDims.d[2] == -1) inputDims.d[2] = target_height_;
        if (inputDims.d[3] == -1) inputDims.d[3] = target_width_;
        
        if (!context_->setInputShape(inputTensorName, inputDims)) {
            std::cerr << "Failed to set input shape for tensor: " << inputTensorName << std::endl;
            return false;
        }
        
    }
    
    // auto start_time = std::chrono::high_resolution_clock::now();
    // // 分配或重新分配内存以适应当前的输入形状
    if (!AllocateBindings()) {
        std::cerr << "Failed to allocate bindings for current input shape" << std::endl;
        return false;
    }
    std::cout << "Setup IO bindings completed. Memory allocation will be done during inference." << std::endl;
    return true;
}

bool PureTRTPPSegImpl::LoadEngine(const std::string& engine_file_path) {
    // 读取 engine 文件
    std::ifstream engine_file(engine_file_path, std::ios::binary);
    if (!engine_file.good()) {
        std::cerr << "Failed to open engine file: " << engine_file_path << std::endl;
        return false;
    }
    
    engine_file.seekg(0, std::ios::end);
    size_t size = engine_file.tellg();
    engine_file.seekg(0, std::ios::beg);
    
    std::vector<char> engine_data(size);
    engine_file.read(engine_data.data(), size);
    engine_file.close();
    
    // 创建 runtime
    runtime_ = std::shared_ptr<IRuntime>(createInferRuntime(logger_));
    if (!runtime_) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }
    
    // 反序列化 engine
    engine_ = std::shared_ptr<ICudaEngine>(
        runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }
    
    // 设置IO绑定
    return setupIOBindings();
}

bool PureTRTPPSegImpl::AllocateBindings() {
    if (!engine_ || !context_) {
        std::cerr << "Engine or context is null" << std::endl;
        return false;
    }

    // 清理之前分配的内存
    for (auto& binding : bindings_) {
        if (binding) {
            cudaFree(binding);
            binding = nullptr;
        }
    }

    // 检查GPU内存状态
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "GPU Memory - Free: " << free_mem / (1024*1024) << " MB, Total: " 
              << total_mem / (1024*1024) << " MB" << std::endl;

    int32_t nbIOTensors = engine_->getNbIOTensors();
    bindings_.resize(nbIOTensors);
    binding_sizes_.resize(nbIOTensors);
    
    size_t total_required_memory = 0;
    
    for (int32_t i = 0; i < nbIOTensors; ++i) {
        const char* tensorName = engine_->getIOTensorName(i);
        
        // 获取当前张量形状 - 对于动态张量，使用context中设置的形状
        Dims dims;
        if (engine_->getTensorIOMode(tensorName) == TensorIOMode::kINPUT) {
            // 对于输入张量，使用context中的当前形状
            dims = context_->getTensorShape(tensorName);
        } else {
            // 对于输出张量，形状可能是动态推断的
            dims = context_->getTensorShape(tensorName);
        }
        
        // 验证维度有效性
        size_t size = 1;
        bool validDims = true;
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] <= 0) {
                std::cerr << "Error: Invalid dimension for tensor '" << tensorName 
                          << "' at index " << j << ": " << dims.d[j] << std::endl;
                validDims = false;
                break;
            }
            size *= dims.d[j];
        }
        
        if (!validDims) {
            std::cerr << "Error: Cannot allocate memory for tensor with invalid dimensions: " << tensorName << std::endl;
            return false;
        }
        
        // 获取张量数据类型并计算准确的字节大小
        auto dataType = engine_->getTensorDataType(tensorName);
        size_t elementSize = 0;
        const char* dataTypeStr = "";
        
        switch (dataType) {
            case DataType::kFLOAT:
                elementSize = sizeof(float);
                dataTypeStr = "FLOAT";
                break;
            case DataType::kHALF:
                elementSize = sizeof(uint16_t);
                dataTypeStr = "HALF";
                break;
            case DataType::kINT8:
                elementSize = sizeof(int8_t);
                dataTypeStr = "INT8";
                break;
            case DataType::kINT32:
                elementSize = sizeof(int32_t);
                dataTypeStr = "INT32";
                break;
            case DataType::kBOOL:
                elementSize = sizeof(bool);
                dataTypeStr = "BOOL";
                break;
            default:
                std::cerr << "Unsupported data type for tensor: " << tensorName << std::endl;
                return false;
        }
        
        size *= elementSize;
        binding_sizes_[i] = size;
        total_required_memory += size;
        
        std::cout << "Tensor '" << tensorName << "' - Shape: [";
        for (int j = 0; j < dims.nbDims; ++j) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << "], Type: " << dataTypeStr << ", Size: " << size / (1024*1024) << " MB" << std::endl;
        
        // 检查是否有足够的内存
        if (size > free_mem) {
            std::cerr << "Error: Not enough GPU memory for tensor '" << tensorName 
                      << "'. Required: " << size / (1024*1024) << " MB, Available: " 
                      << free_mem / (1024*1024) << " MB" << std::endl;
            return false;
        }
        
        // 分配 GPU 内存
        cudaError_t cuda_status = cudaMalloc(&bindings_[i], size);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to allocate GPU memory for tensor: " << tensorName 
                      << " (size: " << size / (1024*1024) << " MB)" << std::endl;
            std::cerr << "CUDA Error: " << cudaGetErrorString(cuda_status) << std::endl;
            
            // 清理已分配的内存
            for (int32_t j = 0; j < i; ++j) {
                if (bindings_[j]) {
                    cudaFree(bindings_[j]);
                    bindings_[j] = nullptr;
                }
            }
            return false;
        }
        
        // 更新可用内存
        cudaMemGetInfo(&free_mem, &total_mem);
        std::cout << "Successfully allocated " << size / (1024*1024) << " MB for tensor: " 
                  << tensorName << ". Remaining GPU memory: " << free_mem / (1024*1024) << " MB" << std::endl;
    }
    
    std::cout << "Total GPU memory allocated: " << total_required_memory / (1024*1024) << " MB" << std::endl;
    return true;
}

// bool PureTRTPPSegImpl::reallocateBindings() {
//     if (!engine_ || !context_) {
//         std::cerr << "Engine or context is null" << std::endl;
//         return false;
//     }

//     // 清理现有内存
//     for (auto& binding : bindings_) {
//         if (binding) {
//             cudaFree(binding);
//             binding = nullptr;
//         }
//     }

//     // 检查GPU内存状态
//     size_t free_mem, total_mem;
//     cudaMemGetInfo(&free_mem, &total_mem);
//     std::cout << "Reallocating GPU Memory - Free: " << free_mem / (1024*1024) 
//               << " MB, Total: " << total_mem / (1024*1024) << " MB" << std::endl;

//     int32_t nbIOTensors = engine_->getNbIOTensors();
//     bindings_.resize(nbIOTensors);
    
//     binding_sizes_.resize(nbIOTensors);
    
//     for (int32_t i = 0; i < nbIOTensors; ++i) {
//         const char* tensorName = engine_->getIOTensorName(i);
        
//         // 获取当前实际的张量形状（可能已经通过setInputShape设置）
//         Dims dims;
//         if (engine_->getTensorIOMode(tensorName) == TensorIOMode::kINPUT && context_) {
//             dims = context_->getTensorShape(tensorName);
//         } else {
//             dims = engine_->getTensorShape(tensorName);
//         }
        
//         size_t size = 1;
//         for (int j = 0; j < dims.nbDims; ++j) {
//             if (dims.d[j] <= 0) {
//                 std::cerr << "Error: Invalid dimension for tensor '" << tensorName 
//                           << "' at index " << j << ": " << dims.d[j] << std::endl;
//                 return false;
//             }
//             size *= dims.d[j];
//         }
        
//         // 获取数据类型大小
//         auto dataType = engine_->getTensorDataType(tensorName);
//         size_t elementSize = 0;
//         switch (dataType) {
//             case DataType::kFLOAT: elementSize = sizeof(float); break;
//             case DataType::kHALF: elementSize = sizeof(uint16_t); break;
//             case DataType::kINT8: elementSize = sizeof(int8_t); break;
//             case DataType::kINT32: elementSize = sizeof(int32_t); break;
//             case DataType::kBOOL: elementSize = sizeof(bool); break;
//             default:
//                 std::cerr << "Unsupported data type for tensor: " << tensorName << std::endl;
//                 return false;
//         }
        
//         size *= elementSize;
//         binding_sizes_[i] = size;
        
//         // 分配GPU内存
//         cudaError_t cuda_status = cudaMalloc(&bindings_[i], size);
//         if (cuda_status != cudaSuccess) {
//             std::cerr << "Failed to reallocate GPU memory for tensor: " << tensorName 
//                       << " (size: " << size / (1024*1024) << " MB)" << std::endl;
//             std::cerr << "CUDA Error: " << cudaGetErrorString(cuda_status) << std::endl;
//             return false;
//         }
        
//         std::cout << "Reallocated " << size / (1024*1024) << " MB for tensor: " << tensorName << std::endl;
//     }
    
//     return true;
// }


bool PureTRTPPSegImpl::Predict(const std::vector<cv::Mat>& input_images, 
                          std::vector<SegmentationResult>& results) {
    int batch_size = input_images.size();                            
    if (input_images.empty()) {
        std::cerr << "Input images are empty" << std::endl;
        return false;
    }
    
    if (!context_ || !engine_) {
        std::cerr << "Engine or context is not initialized" << std::endl;
        return false;
    }
    
    // 记录原始图像尺寸
    std::vector<std::array<int, 2>> original_shapes;
    for (const auto& image : input_images) {
        original_shapes.push_back({image.rows, image.cols});
    }
    
    // 设置所有输入张量的维度 - 参考 sampleDynamicReshape 的方式
    // for (size_t i = 0; i < input_names_.size(); ++i) {
    //     const char* inputTensorName = input_names_[i].c_str();
        
    //     // 获取该输入张量的原始形状以了解维度结构
    //     auto originalDims = engine_->getTensorShape(inputTensorName);
        
    //     // 创建新的输入维度，保持原有结构但设置具体值
    //     Dims inputDims = originalDims;
        
    //     // 对于典型的图像输入：[batch_size, channels, height, width]
    //     inputDims.d[0] = input_images.size();  // batch size
    //     // 保持通道数不变，通常是3
    //     if (inputDims.d[1] == -1) inputDims.d[1] = 3;
    //     // 设置高度和宽度
    //     if (inputDims.d[2] == -1) inputDims.d[2] = target_height_;
    //     if (inputDims.d[3] == -1) inputDims.d[3] = target_width_;
        
    //     if (!context_->setInputShape(inputTensorName, inputDims)) {
    //         std::cerr << "Failed to set input shape for tensor: " << inputTensorName << std::endl;
    //         return false;
    //     }
        
    // }
    
    // // auto start_time = std::chrono::high_resolution_clock::now();
    // // // 分配或重新分配内存以适应当前的输入形状
    // if (!AllocateBindings()) {
    //     std::cerr << "Failed to allocate bindings for current input shape" << std::endl;
    //     return false;
    // }
    // auto end_time = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double, std::milli> allocation_duration = end_time - start_time;
    // std::cout << "AllocateBindings Memory allocation time: " << allocation_duration.count() << " ms" << std::endl;
    
    
    // 设置张量地址 - 使用新的API
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* tensorName = engine_->getIOTensorName(i);
        context_->setTensorAddress(tensorName, bindings_[i]);
    }
    
    // 预处理 - 假设第一个输入张量是图像数据
    if (!input_names_.empty()) {
        if (!Preprocess_cuda(input_images, static_cast<float*>(bindings_[0]))) {
            std::cerr << "Failed to preprocess images" << std::endl;
            return false;
        }
    }
    
    bool status = context_->executeV2(bindings_.data());
    if (!status) {
        std::cerr << "Failed to execute TensorRT inference" << std::endl;
        return false;
    }
    
    // 同步CUDA流
    cudaStreamSynchronize(stream_);
    
    // 获取输出结果 - 假设第一个输出张量是分割结果
    if (!output_names_.empty() && bindings_.size() > 1) {
        size_t output_size = binding_sizes_[1] / sizeof(int32_t);
        return Postprocess_cuda((int32_t*)bindings_[1], batch_size, results);
    }
    
    return false;
}
bool PureTRTPPSegImpl::Preprocess_cuda(const std::vector<cv::Mat>& input_images,
                             float* gpu_input){
    int count = 0;
    int data_size = target_width_ * target_height_ * 3; // 假设3通道输入

    for(const auto& image : input_images){
        int channels = image.channels();
        
        // 确保图像数据是连续的
        if (!image.isContinuous()) {
            std::cerr << "Input image data must be continuous" << std::endl;
            return false;
        }
        
        int src_width = image.cols;
        int src_height = image.rows;
        
        // 分配GPU内存用于输入图像
        size_t input_size = src_height * src_width * channels * sizeof(uint8_t);
        
        
        // 检查并重新分配GPU内存（如果需要）
        if(input_size > src_device_data_size_){
            if(src_device_data_){
                cudaFree(src_device_data_);
                src_device_data_ = nullptr;
            }
            src_device_data_size_ = input_size;
            cudaError_t cuda_status = cudaMalloc((void**)&src_device_data_, src_device_data_size_);
            if (cuda_status != cudaSuccess) {
                std::cerr << "Failed to allocate GPU memory for input image: " << cudaGetErrorString(cuda_status) << std::endl;
                src_device_data_ = nullptr;
                src_device_data_size_ = 0;
                return false;
            }
        }
        
        // 验证指针和数据有效性
        if (src_device_data_ == nullptr) {
            std::cerr << "src_device_data_ is null" << std::endl;
            return false;
        }
        
        if (image.data == nullptr) {
            std::cerr << "Image data is null" << std::endl;
            return false;
        }
        
        // 将原始图像数据复制到GPU
        cudaError_t cuda_status = cudaMemcpy(src_device_data_, image.data, input_size, cudaMemcpyHostToDevice);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to copy input image to GPU: " << cudaGetErrorString(cuda_status) 
                      << " (input_size: " << input_size << ", image.total(): " << image.total() 
                      << ", image.elemSize(): " << image.elemSize() << ")" << std::endl;
            return false;
        }
        // 调用CUDA kernel进行resize和归一化
        CUDAKernel::resize_bilinear_and_normalize(
                    src_device_data_, src_width * channels, src_width,
                    src_height, gpu_input + count * data_size, target_width_,
                    target_height_, normalize_, stream_);
        count++;           
        
        // 同步CUDA操作
        cudaDeviceSynchronize();
    }
    
    
    // 将gpu_input转换为OpenCV Mat显示
    // 分配CPU内存来存储GPU数据
    // std::vector<float> cpu_data(dst_height * dst_width * 3);
    
    // // 从GPU复制数据到CPU
    // cuda_status = cudaMemcpy(cpu_data.data(), gpu_input, 
    //                        dst_height * dst_width * 3 * sizeof(float), 
    //                        cudaMemcpyDeviceToHost);
    // if (cuda_status != cudaSuccess) {
    //     std::cerr << "Failed to copy GPU data to CPU: " << cudaGetErrorString(cuda_status) << std::endl;
    //     cudaFree(src_device_data_);
    //     return false;
    // }
    
    // // 创建OpenCV Mat (数据格式为CHW，需要转换为HWC)
    // // 将CHW转换为HWC格式
    // cv::Mat hwc_mat(dst_height, dst_width, CV_32FC3);
    
    // // 重新排列数据从CHW到HWC
    // for (int c = 0; c < 3; ++c) {
    //     for (int h = 0; h < dst_height; ++h) {
    //         for (int w = 0; w < dst_width; ++w) {
    //             int chw_idx = c * dst_height * dst_width + h * dst_width + w;
    //             hwc_mat.at<cv::Vec3f>(h, w)[c] = cpu_data[chw_idx];
    //         }
    //     }
    // }
    
    // // 检查数据范围
    // double min_val, max_val;
    // cv::minMaxLoc(hwc_mat, &min_val, &max_val);
    // std::cout << "Data range: [" << min_val << ", " << max_val << "]" << std::endl;
    
    // // 将float数据转换为8位无符号整数用于显示和保存
    // cv::Mat display_mat;
    // if (max_val <= 1.0 && min_val >= -1.0) {
    //     // 如果数据在[-1,1]或[0,1]范围内，需要反归一化
    //     // 考虑到normalize_使用的参数：mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
    //     // 反归一化公式：pixel = (normalized_pixel * std + mean) * 255
    //     cv::Mat denormalized_mat;
    //     hwc_mat.copyTo(denormalized_mat);
        
    //     // 反归一化：先乘以std，再加上mean
    //     std::vector<cv::Mat> channels;
    //     cv::split(denormalized_mat, channels);
    //     for (int c = 0; c < 3; ++c) {
    //         channels[c] = channels[c] * 0.5f + 0.5f; // std=0.5, mean=0.5
    //     }
    //     cv::merge(channels, denormalized_mat);
        
    //     // 转换到[0,255]范围
    //     denormalized_mat.convertTo(display_mat, CV_8UC3, 255.0);
    // } else {
    //     // 如果数据范围不在预期范围内，直接缩放
    //     hwc_mat.convertTo(display_mat, CV_8UC3, 255.0 / max_val);
    // }
    
    // // 显示图像
    // std::cout << "Displaying GPU processed image (size: " << display_mat.cols << "x" << display_mat.rows << ")" << std::endl;
    
    // // 保存图像以便查看
    // cv::imwrite("gpu_processed_image.jpg", display_mat);
    // std::cout << "GPU processed image saved as 'gpu_processed_image.jpg'" << std::endl;
    // exit(0);
    // // 可选：显示图像窗口（如果有GUI环境）
    // #ifdef DISPLAY_IMAGES
    // cv::imshow("GPU Processed Image", display_mat);
    // cv::waitKey(1000); // 显示1秒
    // cv::destroyAllWindows();
    // #endif
    
    // 清理GPU内存
    
    return true;
}
// bool PureTRTPPSegImpl::Preprocess(const std::vector<cv::Mat>& input_images,
//                              float* gpu_input) {
//     if (input_images.empty()) {
//         std::cerr << "No input images to preprocess" << std::endl;
//         return false;
//     }
    
//     int batch_size = input_images.size();
//     int channels = 3;
//     int height = target_height_;
//     int width = target_width_;
    
//     std::cout << "Preprocessing batch of " << batch_size << " images" << std::endl;
    
//     // 创建批量数据的容器
//     std::vector<float> batch_data(batch_size * channels * height * width);
//     auto start_time = std::chrono::high_resolution_clock::now();
//     for (int b = 0; b < batch_size; ++b) {
//         cv::Mat processed = input_images[b];
        
//         is_contain_resize_op_ = true;
//         if (is_contain_resize_op_) {
//             int resize_width = target_width_;
//             int resize_height = target_height_;
            
//             // 处理竖屏情况
//             if (is_vertical_screen_ && (resize_width > resize_height)) {
//                 std::swap(resize_width, resize_height);
//             }
            
//             processed = Resize(processed, resize_width, resize_height);
//         }
        
//         // 3. Normalize (如果需要)
//         disable_normalize_ = false; // 默认启用归一化
//         if (!disable_normalize_) {
//             processed = Normalize(processed, mean_, std_);
//         }
        
//         // 4. HWC2CHW转换并放入批量数据中
//         std::vector<cv::Mat> channels_vec;
//         cv::split(processed, channels_vec);
        
//         // 将CHW数据复制到批量数据的对应位置
//         for (int c = 0; c < channels && c < channels_vec.size(); ++c) {
//             float* channel_data = channels_vec[c].ptr<float>();
//             float* batch_channel_ptr = batch_data.data() + 
//                                      b * channels * height * width + 
//                                      c * height * width;
            
//             std::memcpy(batch_channel_ptr, channel_data, height * width * sizeof(float));
//         }
        
//         std::cout << "Processed image " << (b + 1) << "/" << batch_size << std::endl;
//     }
//     auto end_time = std::chrono::high_resolution_clock::now();
//     std::chrono::duration<double, std::milli> duration = end_time - start_time;
//     std::cout << "Preprocessing time: " << duration.count() << " ms" << std::endl; // 50ms
//     // 将批量数据复制到GPU
    
//     size_t total_size = batch_data.size() * sizeof(float);
//     if (cudaMemcpy(gpu_input, batch_data.data(), total_size, 
//                   cudaMemcpyHostToDevice) != cudaSuccess) {
//         std::cerr << "Failed to copy batch data to GPU" << std::endl;
//         return false;
//     }
    
//     std::cout << "Successfully copied " << total_size / (1024*1024) 
//               << " MB of batch data to GPU" << std::endl;
    
//     return true;
// }
bool PureTRTPPSegImpl::Postprocess_cuda(const int32_t* output_device_data, int batch_size,
                              std::vector<SegmentationResult>& results) {
    results.clear();
    
    if (output_shapes_.empty()) {
        std::cerr << "No output shape information" << std::endl;
        return false;
    }
    
    
    // 分析输出张量的维度
    std::vector<int>& output_shape = output_shapes_[0];
    int out_height = 0;
    int out_width = 0;
    
   
    out_height = output_shape[1];
    out_width = output_shape[2];
    
    
    // 确保批处理大小与输入图像数量匹配
    results.resize(batch_size);
    
    // 计算所需的GPU内存大小
    size_t total_elements = batch_size * out_height * out_width;
    size_t required_size = total_elements * sizeof(uint8_t);
    
    // 检查并重新分配GPU内存（如果需要）
    if (required_size > label_device_data_size_) {
        if (label_device_data_) {
            cudaFree(label_device_data_);
            label_device_data_ = nullptr;
        }
        label_device_data_size_ = required_size;
        cudaError_t cuda_status = cudaMalloc((void**)&label_device_data_, label_device_data_size_);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to allocate GPU memory for label conversion: " << cudaGetErrorString(cuda_status) << std::endl;
            label_device_data_ = nullptr;
            label_device_data_size_ = 0;
            return false;
        }
        std::cout << "Allocated " << label_device_data_size_ << " bytes of GPU memory for label conversion" << std::endl;
    }
    
    // 使用CUDA kernel进行int32到uint8的转换
    CUDAKernel::convert_int32_to_uint8(output_device_data, label_device_data_, total_elements, stream_);
    
    // 同步CUDA操作
    cudaStreamSynchronize(stream_);
    
    // 为每个批次创建结果
    for (int b = 0; b < batch_size; ++b) {
        SegmentationResult& result = results[b];
        
        // 从GPU复制该批次的数据到CPU
        size_t batch_size_bytes = out_height * out_width * sizeof(uint8_t);
        uint8_t* batch_gpu_ptr = label_device_data_ + b * out_height * out_width;
        result.label_map.resize(out_height * out_width);
        cudaError_t cuda_status = cudaMemcpy(result.label_map.data(), batch_gpu_ptr, batch_size_bytes, cudaMemcpyDeviceToHost);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to copy batch " << b << " data from GPU: " << cudaGetErrorString(cuda_status) << std::endl;
            return false;
        }
        // cv::Mat label_map(1024, 1024, CV_8UC1, const_cast<uint8_t*>(result.label_map.data()));
        // cv::imwrite("sdk_mask_output.jpg", label_map * 255);
    }
    return true;
}
bool PureTRTPPSegImpl::Postprocess(const std::vector<int32_t>& output_data,
                              const std::vector<std::array<int, 2>>& original_shapes,
                              std::vector<SegmentationResult>& results) {
    // results.clear();
    
    // if (output_shapes_.empty()) {
    //     std::cerr << "No output shape information" << std::endl;
    //     return false;
    // }
    
    // // 分析输出张量的维度
    // std::vector<int>& output_shape = output_shapes_[0];
    // int batch_size = 0;
    // int out_height = 0;
    // int out_width = 0;
    
    // // 3D输出: [batch, height, width] - 已经过argmax
    // if (output_shape[0] == -1) {
    //     // 动态batch维度，使用实际输入的batch大小
    //     batch_size = original_shapes.size();
    // } else {
    //     batch_size = output_shape[0];
    // }
    // out_height = output_shape[1];
    // out_width = output_shape[2];
    
    // // 确保批处理大小与输入图像数量匹配
    // results.resize(batch_size);
    
    // for (int b = 0; b < batch_size; ++b) {
    //     SegmentationResult& result = results[b];
    //     result.original_height = original_shapes[b][0];
    //     result.original_width = original_shapes[b][1];
    //     std::cout << "Processing batch " << b 
    //               << " with original size (" << result.original_height 
    //               << ", " << result.original_width << ")" << std::endl;
        
    //     cv::Mat label_map;
        
    //     // 输出已经是标签图 [batch, height, width]
    //     label_map = cv::Mat(out_height, out_width, CV_8UC1);
        
    //     // 拷贝并转换数据类型
    //     const int32_t* batch_data = output_data.data() + b * out_height * out_width;
    //     for (int h = 0; h < out_height; ++h) {
    //         for (int w = 0; w < out_width; ++w) {
    //             int idx = h * out_width + w;
    //             label_map.at<uint8_t>(h, w) = static_cast<uint8_t>(batch_data[idx]);
                
    //         }
    //     }
        
    //     // 对于argmax输出，不提供score_map
    //     // score_map = cv::Mat();
            
        
        
    //     // 调整到原始图像尺寸
    //     bool need_resize = (out_height != result.original_height || out_width != result.original_width);
    //     if (need_resize) {
    //         std::cout << "Resizing from (" << out_height << ", " << out_width 
    //                   << ") to (" << result.original_height << ", " << result.original_width << ")" << std::endl;
            
    //         // 对标签图使用最近邻插值
    //         cv::resize(label_map, label_map, 
    //                   cv::Size(result.original_width, result.original_height), 
    //                   0, 0, cv::INTER_NEAREST);
            
    //         // 对分数图使用线性插值（如果存在）
    //         // if (!score_map.empty()) {
    //         //     cv::resize(score_map, score_map, 
    //         //               cv::Size(result.original_width, result.original_height), 
    //         //               0, 0, cv::INTER_LINEAR);
    //         // }
    //     }
        
    //     result.label_map = label_map;
    //     // result.score_map = score_map;
        
    //     // 收集检测到的标签ID
    //     result.label_ids.clear();
    //     std::set<uint8_t> unique_labels_set;
        
    //     // 使用更高效的方式收集唯一标签
    //     const uint8_t* label_ptr = label_map.ptr<uint8_t>();
    //     int total_pixels = result.original_height * result.original_width;
        
    //     for (int i = 0; i < total_pixels; ++i) {
    //         unique_labels_set.insert(label_ptr[i]);
    //     }
        
    //     // 转换为vector并排序
    //     for (uint8_t label : unique_labels_set) {
    //         result.label_ids.push_back(static_cast<int>(label));
    //     }
        
    //     std::cout << "Batch " << b << " processed: detected " << result.label_ids.size() 
    //               << " unique labels" << std::endl;
    // }
    
    return true;
}


// 工厂函数，用于创建实现类实例
std::unique_ptr<PureTRTPPSeg> CreatePureTRTPPSeg() {
    return std::unique_ptr<PureTRTPPSeg>(new PureTRTPPSegImpl());
}

bool releasePureTRTPPSeg(std::unique_ptr<PureTRTPPSeg>& model) {
    if (model) {
        model.reset();
        return true;
    }
    return false;
}