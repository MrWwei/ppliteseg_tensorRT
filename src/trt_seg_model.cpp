#include "trt_seg_model.h"
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <memory>
#include <set>
#include <cfloat>
#include <chrono>
#include <fstream>
#include <array>
#include <regex>
#include "aes_key.hpp"
#include "preprocessor.h"
#include "postprocessor.h"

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
    
    // 模块实例
    std::unique_ptr<ModelBuilder> model_builder_;
    std::unique_ptr<Preprocessor> preprocessor_;
    std::unique_ptr<Postprocessor> postprocessor_;
    
    // 预处理配置
    int target_width_ = 1024;
    int target_height_ = 1024;
    
    // 内部方法
    bool setupIOBindings();
    bool AllocateBindings();
};

using namespace nvinfer1;

PureTRTPPSegImpl::PureTRTPPSegImpl() : stream_(nullptr) {
    // 初始化CUDA流
    cudaError_t cuda_status = cudaStreamCreate(&stream_);
    if (cuda_status != cudaSuccess) {
        std::cerr << "Failed to create CUDA stream: " << cudaGetErrorString(cuda_status) << std::endl;
        stream_ = nullptr;
    }
    
    // 初始化模块
    model_builder_.reset(new ModelBuilder());
    preprocessor_.reset(new Preprocessor());
    postprocessor_.reset(new Postprocessor());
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
    
    // 4. 清理引擎和运行时（按正确顺序）
    if (engine_) {
        engine_.reset();
    }
    
    if (runtime_) {
        runtime_.reset();
    }
    
    // 5. 确保CUDA上下文同步
    cudaDeviceSynchronize();
}

bool PureTRTPPSegImpl::Init(const PPSegInitParameters& params) {
    target_width_ = params.image_size;
    target_height_ = params.image_size;
    
    // 初始化预处理器和后处理器
    if (!preprocessor_->Init(target_width_, target_height_)) {
        std::cerr << "Failed to initialize preprocessor" << std::endl;
        return false;
    }
    preprocessor_->SetStream(stream_);
    
    if (!postprocessor_->Init(target_width_, target_height_)) {
        std::cerr << "Failed to initialize postprocessor" << std::endl;
        return false;
    }
    postprocessor_->SetStream(stream_);
    
    // // 检查文件后缀是.enc吗
    // std::string model_path = params.model_path;
    // CryptoPP::SecByteBlock key;
    // xtkj::aestool::getKey(key);
    // std::regex pattern(".+\\enc$");  // 正则表达式模式匹配以.enc结尾的字符串
    // bool isEnc = std::regex_match(model_path, pattern);
    // if (isEnc) {
    //     std::cout << "Model file is encrypted, decrypting..." << std::endl;
    //     std::vector<uchar> model_file_buf;
    //     xtkj::aestool::decrypt_file_to_buffer(model_path.c_str(), key,
    //                                               model_file_buf);
    // }else{

    // }

    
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
            return model_builder_->LoadEngine(engine_file_path, runtime_, engine_) && setupIOBindings();
        }
    }
    printf("start build engine from onnx file: %s\n", params.model_path.c_str());
    
    // 从 ONNX 构建 engine
    return model_builder_->BuildEngineFromOnnx(params.model_path, engine_file_path, runtime_, engine_) && setupIOBindings();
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
    
    // 分配或重新分配内存以适应当前的输入形状
    if (!AllocateBindings()) {
        std::cerr << "Failed to allocate bindings for current input shape" << std::endl;
        return false;
    }
    std::cout << "Setup IO bindings completed. Memory allocation will be done during inference." << std::endl;
    return true;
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
    
    // 设置张量地址 - 使用新的API
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* tensorName = engine_->getIOTensorName(i);
        context_->setTensorAddress(tensorName, bindings_[i]);
    }
    
    // 预处理 - 假设第一个输入张量是图像数据
    auto start_time = std::chrono::high_resolution_clock::now();
    if (!input_names_.empty()) {
        if (!preprocessor_->PreprocessCuda(input_images, static_cast<float*>(bindings_[0]))) {
            std::cerr << "Failed to preprocess images" << std::endl;
            return false;
        }
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> preprocess_duration = end_time - start_time;
    std::cout << "Preprocessing time: " << preprocess_duration.count() << " ms" << std::endl;
    start_time = std::chrono::high_resolution_clock::now();
    bool status = context_->executeV2(bindings_.data());
    end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> inference_duration = end_time - start_time;
    std::cout << "Inference time: " << inference_duration.count() << " ms" << std::endl;
    if (!status) {
        std::cerr << "Failed to execute TensorRT inference" << std::endl;
        return false;
    }
    
    // 同步CUDA流
    cudaStreamSynchronize(stream_);
    
    // 获取输出结果 - 假设第一个输出张量是分割结果
    if (!output_names_.empty() && bindings_.size() > 1) {
        return postprocessor_->PostprocessCuda((int32_t*)bindings_[1], batch_size, results);
    }
    
    return false;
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
