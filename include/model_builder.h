#pragma once

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <memory>
#include <string>
#include <iostream>

class ModelBuilder {
public:
    // Logger类
    class Logger : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override {
            if (severity <= Severity::kWARNING) {
                std::cout << msg << std::endl;
            }
        }
    };

    ModelBuilder();
    ~ModelBuilder() = default;

    // 从ONNX文件构建TensorRT引擎
    bool BuildEngineFromOnnx(const std::string& onnx_file_path, 
                            const std::string& engine_file_path,
                            std::shared_ptr<nvinfer1::IRuntime>& runtime,
                            std::shared_ptr<nvinfer1::ICudaEngine>& engine);

    // 从序列化文件加载TensorRT引擎
    bool LoadEngine(const std::string& engine_file_path,
                   std::shared_ptr<nvinfer1::IRuntime>& runtime,
                   std::shared_ptr<nvinfer1::ICudaEngine>& engine);

private:
    Logger logger_;

    // 构建网络
    bool constructNetwork(std::unique_ptr<nvinfer1::IBuilder>& builder,
                         std::unique_ptr<nvinfer1::INetworkDefinition>& network,
                         std::unique_ptr<nvinfer1::IBuilderConfig>& config,
                         std::unique_ptr<nvonnxparser::IParser>& parser,
                         const std::string& onnx_file_path);
};
