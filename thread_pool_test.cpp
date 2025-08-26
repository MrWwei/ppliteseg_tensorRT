#include "include/preprocessor.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>
#include <iostream>
#include <memory>

void compare_thread_performance() {
    std::cout << "=== 线程池 vs 临时线程性能对比测试 ===" << std::endl;
    
    // 创建预处理器
    auto preprocessor = std::unique_ptr<Preprocessor>(new Preprocessor());
    
    // 初始化参数
    int target_width = 1024;
    int target_height = 1024;
    std::vector<float> mean = {0.485, 0.456, 0.406};
    std::vector<float> std = {0.229, 0.224, 0.225};
    int max_batch_size = 16;
    int num_streams = 4;
    
    if (!preprocessor->Init(target_width, target_height, mean, std, max_batch_size, num_streams)) {
        std::cerr << "Failed to initialize preprocessor" << std::endl;
        return;
    }
    
    // 创建测试图像
    std::vector<cv::Mat> test_images;
    int batch_sizes[] = {4, 8, 16};
    
    for (int batch_size : batch_sizes) {
        test_images.clear();
        
        // 生成测试图像
        for (int i = 0; i < batch_size; ++i) {
            int width = 1920;
            int height = 1080;
            cv::Mat image = cv::Mat::zeros(height, width, CV_8UC3);
            cv::randu(image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
            test_images.push_back(image);
        }
        
        // 分配输出内存
        int output_size = batch_size * target_width * target_height * 3;
        float* gpu_output;
        cudaMalloc((void**)&gpu_output, output_size * sizeof(float));
        
        std::cout << "\n=== Batch Size: " << batch_size << " ===" << std::endl;
        
        // 预热
        preprocessor->PreprocessCuda(test_images, gpu_output);
        cudaDeviceSynchronize();
        
        // 多次测试取平均值
        const int num_tests = 10;
        double total_time = 0;
        
        for (int test = 0; test < num_tests; ++test) {
            auto start = std::chrono::high_resolution_clock::now();
            bool success = preprocessor->PreprocessCuda(test_images, gpu_output);
            auto end = std::chrono::high_resolution_clock::now();
            
            if (success) {
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
                total_time += duration.count();
            } else {
                std::cout << "Processing failed in test " << test << std::endl;
                break;
            }
        }
        
        double avg_time_ms = total_time / num_tests / 1000.0;
        double throughput = (double)batch_size / avg_time_ms * 1000.0;
        
        std::cout << "线程池版本:" << std::endl;
        std::cout << "  平均处理时间: " << avg_time_ms << " ms" << std::endl;
        std::cout << "  平均吞吐量: " << throughput << " images/sec" << std::endl;
        std::cout << "  单图像时间: " << avg_time_ms / batch_size << " ms/image" << std::endl;
        
        cudaFree(gpu_output);
    }
}

void thread_pool_stress_test() {
    std::cout << "\n=== 线程池压力测试 ===" << std::endl;
    
    auto preprocessor = std::unique_ptr<Preprocessor>(new Preprocessor());
    
    int target_width = 512;
    int target_height = 512;
    std::vector<float> mean = {0.5, 0.5, 0.5};
    std::vector<float> std = {0.5, 0.5, 0.5};
    int max_batch_size = 32;
    int num_streams = 8;
    
    if (!preprocessor->Init(target_width, target_height, mean, std, max_batch_size, num_streams)) {
        std::cerr << "Failed to initialize preprocessor" << std::endl;
        return;
    }
    
    // 连续处理多个批次
    const int num_batches = 20;
    const int batch_size = 16;
    
    auto total_start = std::chrono::high_resolution_clock::now();
    
    for (int batch = 0; batch < num_batches; ++batch) {
        std::vector<cv::Mat> test_images;
        
        // 生成测试图像
        for (int i = 0; i < batch_size; ++i) {
            int width = 640 + (i % 4) * 160;  // 变化的图像尺寸
            int height = 480 + (i % 3) * 120;
            cv::Mat image = cv::Mat::zeros(height, width, CV_8UC3);
            cv::randu(image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
            test_images.push_back(image);
        }
        
        // 分配输出内存
        int output_size = batch_size * target_width * target_height * 3;
        float* gpu_output;
        cudaMalloc((void**)&gpu_output, output_size * sizeof(float));
        
        auto batch_start = std::chrono::high_resolution_clock::now();
        bool success = preprocessor->PreprocessCuda(test_images, gpu_output);
        auto batch_end = std::chrono::high_resolution_clock::now();
        
        if (success) {
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(batch_end - batch_start);
            std::cout << "Batch " << batch << ": " << duration.count() << " ms" << std::endl;
        } else {
            std::cout << "Batch " << batch << " failed!" << std::endl;
        }
        
        cudaFree(gpu_output);
    }
    
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start);
    
    int total_images = num_batches * batch_size;
    double avg_throughput = (double)total_images / total_duration.count() * 1000.0;
    
    std::cout << "\n压力测试结果:" << std::endl;
    std::cout << "  总图像数: " << total_images << std::endl;
    std::cout << "  总时间: " << total_duration.count() << " ms" << std::endl;
    std::cout << "  平均吞吐量: " << avg_throughput << " images/sec" << std::endl;
}

int main() {
    std::cout << "线程池优化验证程序" << std::endl;
    
    // 检查CUDA设备
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "No CUDA devices found!" << std::endl;
        return -1;
    }
    
    cudaSetDevice(0);
    
    // 获取设备信息
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Using GPU: " << prop.name << std::endl;
    
    // 运行性能对比测试
    compare_thread_performance();
    
    // 运行压力测试
    thread_pool_stress_test();
    
    std::cout << "\n测试完成!" << std::endl;
    return 0;
}
