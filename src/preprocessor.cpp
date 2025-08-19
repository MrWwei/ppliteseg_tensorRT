#include "preprocessor.h"
#include <iostream>
#include <cuda_runtime_api.h>

Preprocessor::Preprocessor() : stream_(nullptr) {
    // 默认初始化normalize_
    float norm_std[3] = {0.5, 0.5, 0.5};
    float norm_mean[3] = {0.5, 0.5, 0.5};
    // float norm_std[3] = {0.229, 0.224, 0.225};
    // float norm_mean[3] = {0.485, 0.456, 0.406};
    normalize_ = CUDAKernel::Norm::mean_std(norm_mean, norm_std, 1/255.0f, CUDAKernel::ChannelType::Invert);
}

Preprocessor::~Preprocessor() {
    // 清理GPU内存
    if (src_device_data_) {
        cudaFree(src_device_data_);
        src_device_data_ = nullptr;
        src_device_data_size_ = 0;
    }
}

bool Preprocessor::Init(int target_width, int target_height, 
                       const std::vector<float>& mean,
                       const std::vector<float>& std) {
    target_width_ = target_width;
    target_height_ = target_height;
    mean_ = mean;
    std_ = std;
    
    // 更新归一化参数
    float norm_std[3] = {std_[0], std_[1], std_[2]};
    float norm_mean[3] = {mean_[0], mean_[1], mean_[2]};
    normalize_ = CUDAKernel::Norm::mean_std(norm_mean, norm_std, 1/255.0f, CUDAKernel::ChannelType::Invert);
    
    std::cout << "Preprocessor initialized with target size: " << target_width_ << "x" << target_height_ << std::endl;
    return true;
}

bool Preprocessor::PreprocessCuda(const std::vector<cv::Mat>& input_images, float* gpu_output) {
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
                    src_height, gpu_output + count * data_size, target_width_,
                    target_height_, normalize_, stream_);
        count++;           
        
        // 同步CUDA操作
        cudaDeviceSynchronize();
    }
    
    return true;
}
