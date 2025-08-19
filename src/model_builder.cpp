#include "model_builder.h"
#include <iostream>
#include <fstream>
#include <cassert>

using namespace nvinfer1;

ModelBuilder::ModelBuilder() {
}

bool ModelBuilder::BuildEngineFromOnnx(const std::string& onnx_file_path, 
                                      const std::string& engine_file_path,
                                      std::shared_ptr<nvinfer1::IRuntime>& runtime,
                                      std::shared_ptr<nvinfer1::ICudaEngine>& engine) {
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
    runtime = std::shared_ptr<IRuntime>(createInferRuntime(logger_));
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }

    // 反序列化 engine
    engine = std::shared_ptr<ICudaEngine>(
        runtime->deserializeCudaEngine(plan->data(), plan->size()));
    if (!engine) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }

    return true;
}

bool ModelBuilder::LoadEngine(const std::string& engine_file_path,
                             std::shared_ptr<nvinfer1::IRuntime>& runtime,
                             std::shared_ptr<nvinfer1::ICudaEngine>& engine) {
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
    runtime = std::shared_ptr<IRuntime>(createInferRuntime(logger_));
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }
    
    // 反序列化 engine
    engine = std::shared_ptr<ICudaEngine>(
        runtime->deserializeCudaEngine(engine_data.data(), size));
    if (!engine) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }
    
    return true;
}

bool ModelBuilder::constructNetwork(std::unique_ptr<IBuilder>& builder,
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
