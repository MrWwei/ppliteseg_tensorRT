#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cuda_runtime_api.h>
#include "preprocess_kernel.cuh"

class Preprocessor {
public:
    Preprocessor();
    ~Preprocessor();

    // 初始化预处理器
    bool Init(int target_width, int target_height, 
              const std::vector<float>& mean = {0.485, 0.456, 0.406},
              const std::vector<float>& std = {0.229, 0.224, 0.225});

    // CUDA预处理接口
    bool PreprocessCuda(const std::vector<cv::Mat>& input_images, float* gpu_output);

    // 设置CUDA流
    void SetStream(cudaStream_t stream) { stream_ = stream; }

private:
    // 预处理参数
    int target_width_ = 1024;
    int target_height_ = 1024;
    std::vector<float> mean_;
    std::vector<float> std_;
    
    // CUDA相关
    cudaStream_t stream_;
    uint8_t* src_device_data_ = nullptr;
    size_t src_device_data_size_ = 0;
    
    // 归一化参数
    CUDAKernel::Norm normalize_;
};
