#include "include/preprocessor.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>
#include <iostream>
#include <memory>

void benchmark_preprocessing() {
    // 创建预处理器
    auto preprocessor = std::make_unique<Preprocessor>();
    
    // 初始化参数
    int target_width = 1024;
    int target_height = 1024;
    std::vector<float> mean = {0.485, 0.456, 0.406};
    std::vector<float> std = {0.229, 0.224, 0.225};
    int max_batch_size = 32;
    int num_streams = 4;
    
    if (!preprocessor->Init(target_width, target_height, mean, std, max_batch_size, num_streams)) {
        std::cerr << "Failed to initialize preprocessor" << std::endl;
        return;
    }
    
    // 创建测试图像
    std::vector<cv::Mat> test_images;
    int batch_sizes[] = {1, 4, 8, 16, 32};
    
    // 生成不同尺寸的测试图像
    for (int batch_size : batch_sizes) {
        test_images.clear();
        
        for (int i = 0; i < batch_size; ++i) {
            // 创建随机尺寸的图像 (模拟真实场景)
            int width = 1920 + (i % 4) * 256;  // 1920-2688
            int height = 1080 + (i % 3) * 180; // 1080-1440
            
            cv::Mat image = cv::Mat::zeros(height, width, CV_8UC3);
            cv::randu(image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
            test_images.push_back(image);
        }
        
        // 分配输出内存
        int output_size = batch_size * target_width * target_height * 3;
        float* gpu_output;
        cudaMalloc((void**)&gpu_output, output_size * sizeof(float));
        
        // 基准测试 - 同步版本
        std::cout << "\n=== Batch Size: " << batch_size << " ===" << std::endl;
        
        auto start = std::chrono::high_resolution_clock::now();
        bool success = preprocessor->PreprocessCuda(test_images, gpu_output);
        auto end = std::chrono::high_resolution_clock::now();
        
        if (success) {
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "Synchronous processing: " << duration.count() << " ms" << std::endl;
            std::cout << "Throughput: " << (float)batch_size / duration.count() * 1000 << " images/sec" << std::endl;
        } else {
            std::cout << "Synchronous processing failed!" << std::endl;
        }
        
        // 基准测试 - 异步版本
        start = std::chrono::high_resolution_clock::now();
        success = preprocessor->PreprocessCudaAsync(test_images, gpu_output);
        
        if (success) {
            // 等待所有流完成
            const auto& streams = preprocessor->GetStreams();
            for (auto stream : streams) {
                cudaStreamSynchronize(stream);
            }
        }
        
        end = std::chrono::high_resolution_clock::now();
        
        if (success) {
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "Asynchronous processing: " << duration.count() << " ms" << std::endl;
            std::cout << "Throughput: " << (float)batch_size / duration.count() * 1000 << " images/sec" << std::endl;
        } else {
            std::cout << "Asynchronous processing failed!" << std::endl;
        }
        
        cudaFree(gpu_output);
    }
}

int main() {
    std::cout << "Starting preprocessor benchmark..." << std::endl;
    
    // 检查CUDA设备
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "No CUDA devices found!" << std::endl;
        return -1;
    }
    
    // 设置CUDA设备
    cudaSetDevice(0);
    
    // 获取设备信息
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Using GPU: " << prop.name << std::endl;
    std::cout << "Global memory: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
    
    benchmark_preprocessing();
    
    std::cout << "Benchmark completed!" << std::endl;
    return 0;
}
