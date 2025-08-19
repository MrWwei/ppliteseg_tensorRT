#pragma once

#include <vector>
#include <cuda_runtime_api.h>
#include "preprocess_kernel.cuh"

// 前向声明
struct SegmentationResult;

class Postprocessor {
public:
    Postprocessor();
    ~Postprocessor();

    // 初始化后处理器
    bool Init(int output_width, int output_height);

    // CUDA后处理接口
    bool PostprocessCuda(const int32_t* output_device_data, int batch_size,
                        std::vector<SegmentationResult>& results);

    // 设置CUDA流
    void SetStream(cudaStream_t stream) { stream_ = stream; }

private:
    // 输出参数
    int output_width_ = 1024;
    int output_height_ = 1024;
    
    // CUDA相关
    cudaStream_t stream_;
    uint8_t* label_device_data_ = nullptr;
    size_t label_device_data_size_ = 0;
};
