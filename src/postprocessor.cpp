#include "postprocessor.h"
#include "trt_seg_model.h"
#include <iostream>
#include <cuda_runtime_api.h>

Postprocessor::Postprocessor() : stream_(nullptr) {
}

Postprocessor::~Postprocessor() {
    // 清理GPU内存
    if (label_device_data_) {
        cudaFree(label_device_data_);
        label_device_data_ = nullptr;
        label_device_data_size_ = 0;
    }
}

bool Postprocessor::Init(int output_width, int output_height) {
    output_width_ = output_width;
    output_height_ = output_height;
    
    std::cout << "Postprocessor initialized with output size: " << output_width_ << "x" << output_height_ << std::endl;
    return true;
}

bool Postprocessor::PostprocessCuda(const int32_t* output_device_data, int batch_size,
                                   std::vector<SegmentationResult>& results) {
    results.clear();
    
    // 确保批处理大小与输入图像数量匹配
    results.resize(batch_size);
    
    // 计算所需的GPU内存大小
    size_t total_elements = batch_size * output_height_ * output_width_;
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
        size_t batch_size_bytes = output_height_ * output_width_ * sizeof(uint8_t);
        uint8_t* batch_gpu_ptr = label_device_data_ + b * output_height_ * output_width_;
        result.label_map.resize(output_height_ * output_width_);
        cudaError_t cuda_status = cudaMemcpy(result.label_map.data(), batch_gpu_ptr, batch_size_bytes, cudaMemcpyDeviceToHost);
        if (cuda_status != cudaSuccess) {
            std::cerr << "Failed to copy batch " << b << " data from GPU: " << cudaGetErrorString(cuda_status) << std::endl;
            return false;
        }
    }
    
    return true;
}
