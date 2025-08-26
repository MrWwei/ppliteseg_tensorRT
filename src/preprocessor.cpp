#include "preprocessor.h"
#include <iostream>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>

// ThreadPool 实现
Preprocessor::ThreadPool::ThreadPool(size_t num_threads) : stop_(false) {
    for (size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex_);
                    condition_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
                    if (stop_ && tasks_.empty()) return;
                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                task();
            }
        });
    }
}

Preprocessor::ThreadPool::~ThreadPool() {
    shutdown();
}

void Preprocessor::ThreadPool::shutdown() {
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        stop_ = true;
    }
    condition_.notify_all();
    for (std::thread &worker : workers_) {
        worker.join();
    }
}

Preprocessor::Preprocessor() : default_stream_(nullptr), thread_pool_(nullptr) {
    // 默认初始化normalize_
    float norm_std[3] = {0.229, 0.224, 0.225};
    float norm_mean[3] = {0.485, 0.456, 0.406};
    normalize_ = CUDAKernel::Norm::mean_std(norm_mean, norm_std, 1/255.0f, CUDAKernel::ChannelType::Invert);
}

Preprocessor::~Preprocessor() {
    CleanupMemoryPools();
    
    // 销毁线程池
    if (thread_pool_) {
        thread_pool_->shutdown();
        thread_pool_.reset();
    }
    
    // 销毁CUDA流
    for (auto& stream : streams_) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    streams_.clear();
}

bool Preprocessor::Init(int target_width, int target_height, 
                       const std::vector<float>& mean,
                       const std::vector<float>& std,
                       int max_batch_size,
                       int num_streams) {
    target_width_ = target_width;
    target_height_ = target_height;
    mean_ = mean;
    std_ = std;
    max_batch_size_ = max_batch_size;
    num_streams_ = num_streams;
    
    // 更新归一化参数
    float norm_std[3] = {std_[0], std_[1], std_[2]};
    float norm_mean[3] = {mean_[0], mean_[1], mean_[2]};
    normalize_ = CUDAKernel::Norm::mean_std(norm_mean, norm_std, 1/255.0f, CUDAKernel::ChannelType::Invert);
    
    // 创建CUDA流
    streams_.resize(num_streams_);
    for (int i = 0; i < num_streams_; ++i) {
        cudaError_t status = cudaStreamCreate(&streams_[i]);
        if (status != cudaSuccess) {
            std::cerr << "Failed to create CUDA stream " << i << ": " << cudaGetErrorString(status) << std::endl;
            return false;
        }
    }
    default_stream_ = streams_[0];
    
    // 创建线程池
    thread_pool_.reset(new ThreadPool(num_streams_));
    
    // 预分配内存池
    size_t max_image_size = GetMaxImageSize();
    if (!InitializeMemoryPools(max_batch_size_, max_image_size)) {
        std::cerr << "Failed to initialize memory pools" << std::endl;
        return false;
    }
    
    std::cout << "Preprocessor initialized:" << std::endl;
    std::cout << "  Target size: " << target_width_ << "x" << target_height_ << std::endl;
    std::cout << "  Max batch size: " << max_batch_size_ << std::endl;
    std::cout << "  Number of streams: " << num_streams_ << std::endl;
    std::cout << "  GPU memory pool: " << gpu_memory_pool_.total_size / (1024*1024) << " MB" << std::endl;
    std::cout << "  Pinned memory pool: " << pinned_memory_pool_.total_size / (1024*1024) << " MB" << std::endl;
    
    return true;
}

size_t Preprocessor::GetMaxImageSize() const {
    // 假设最大图像尺寸为4K分辨率，3通道
    return 4096 * 4096 * 3 * sizeof(uint8_t);
}

bool Preprocessor::InitializeMemoryPools(int max_batch_size, int max_image_size) {
    // 清理旧的内存池
    CleanupMemoryPools();
    
    // 初始化GPU内存池
    gpu_memory_pool_.per_image_size = max_image_size;
    gpu_memory_pool_.max_images = max_batch_size;
    gpu_memory_pool_.total_size = gpu_memory_pool_.per_image_size * gpu_memory_pool_.max_images;
    
    cudaError_t status = cudaMalloc((void**)&gpu_memory_pool_.device_data, gpu_memory_pool_.total_size);
    if (status != cudaSuccess) {
        std::cerr << "Failed to allocate GPU memory pool: " << cudaGetErrorString(status) << std::endl;
        return false;
    }
    
    // 初始化固定内存池用于异步传输
    pinned_memory_pool_.per_image_size = max_image_size;
    pinned_memory_pool_.max_images = max_batch_size;
    pinned_memory_pool_.total_size = pinned_memory_pool_.per_image_size * pinned_memory_pool_.max_images;
    
    status = cudaMallocHost((void**)&pinned_memory_pool_.host_data, pinned_memory_pool_.total_size);
    if (status != cudaSuccess) {
        std::cerr << "Failed to allocate pinned memory pool: " << cudaGetErrorString(status) << std::endl;
        cudaFree(gpu_memory_pool_.device_data);
        gpu_memory_pool_.device_data = nullptr;
        return false;
    }
    
    return true;
}

void Preprocessor::CleanupMemoryPools() {
    if (gpu_memory_pool_.device_data) {
        cudaFree(gpu_memory_pool_.device_data);
        gpu_memory_pool_.device_data = nullptr;
        gpu_memory_pool_.total_size = 0;
    }
    
    if (pinned_memory_pool_.host_data) {
        cudaFreeHost(pinned_memory_pool_.host_data);
        pinned_memory_pool_.host_data = nullptr;
        pinned_memory_pool_.total_size = 0;
    }
}

bool Preprocessor::PreprocessCuda(const std::vector<cv::Mat>& input_images, float* gpu_output) {
    if (input_images.empty()) {
        std::cerr << "Input images vector is empty" << std::endl;
        return false;
    }
    
    if (input_images.size() > max_batch_size_) {
        std::cerr << "Batch size " << input_images.size() << " exceeds maximum " << max_batch_size_ << std::endl;
        return false;
    }
    
    auto total_start = std::chrono::high_resolution_clock::now();
    
    int batch_size = input_images.size();
    int data_size = target_width_ * target_height_ * 3; // 输出数据大小
    
    // 使用线程池并行处理
    int images_per_stream = (batch_size + num_streams_ - 1) / num_streams_;
    std::vector<std::future<bool>> futures;
    
    for (int stream_idx = 0; stream_idx < num_streams_; ++stream_idx) {
        int start_idx = stream_idx * images_per_stream;
        int end_idx = std::min(start_idx + images_per_stream, batch_size);
        
        if (start_idx >= batch_size) break;
        
        // 提交任务到线程池
        auto future = thread_pool_->enqueue([this, &input_images, gpu_output, start_idx, end_idx, stream_idx, data_size]() -> bool {
            cudaStream_t current_stream = streams_[stream_idx];
            
            for (int i = start_idx; i < end_idx; ++i) {
                const cv::Mat& image = input_images[i];
                
                // 验证图像数据
                if (!image.isContinuous()) {
                    std::cerr << "Image " << i << " data must be continuous" << std::endl;
                    return false;
                }
                
                int channels = image.channels();
                int src_width = image.cols;
                int src_height = image.rows;
                size_t input_size = src_height * src_width * channels * sizeof(uint8_t);
                
                // 检查是否超出内存池大小
                if (input_size > gpu_memory_pool_.per_image_size) {
                    std::cerr << "Image " << i << " size " << input_size 
                              << " exceeds memory pool per-image size " << gpu_memory_pool_.per_image_size << std::endl;
                    return false;
                }
                
                // 计算在内存池中的偏移
                uint8_t* gpu_input_ptr = gpu_memory_pool_.device_data + i * gpu_memory_pool_.per_image_size;
                uint8_t* pinned_input_ptr = pinned_memory_pool_.host_data + i * pinned_memory_pool_.per_image_size;
                
                // 先复制到固定内存，然后异步传输到GPU
                std::memcpy(pinned_input_ptr, image.data, input_size);
                
                cudaError_t status = cudaMemcpyAsync(gpu_input_ptr, pinned_input_ptr, input_size, 
                                                   cudaMemcpyHostToDevice, current_stream);
                if (status != cudaSuccess) {
                    std::cerr << "Failed to copy image " << i << " to GPU: " << cudaGetErrorString(status) << std::endl;
                    return false;
                }
                
                // 调用CUDA kernel进行resize和归一化
                CUDAKernel::resize_bilinear_and_normalize(
                    gpu_input_ptr, src_width * channels, src_width,
                    src_height, gpu_output + i * data_size, target_width_,
                    target_height_, normalize_, current_stream);
            }
            return true;
        });
        
        futures.push_back(std::move(future));
    }
    
    // 等待所有任务完成并检查结果
    bool all_success = true;
    for (auto& future : futures) {
        try {
            bool result = future.get();
            if (!result) {
                all_success = false;
            }
        } catch (const std::exception& e) {
            std::cerr << "Thread pool task exception: " << e.what() << std::endl;
            all_success = false;
        }
    }
    
    if (!all_success) {
        return false;
    }
    
    // 同步所有流
    for (auto& stream : streams_) {
        cudaStreamSynchronize(stream);
    }
    
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start);
    
    std::cout << "Batch preprocessing completed: " << batch_size << " images in " 
              << total_duration.count() << " ms (" 
              << (float)total_duration.count() / batch_size << " ms/image)" << std::endl;
    
    return true;
}

bool Preprocessor::PreprocessCudaAsync(const std::vector<cv::Mat>& input_images, float* gpu_output) {
    if (input_images.empty()) {
        std::cerr << "Input images vector is empty" << std::endl;
        return false;
    }
    
    if (input_images.size() > max_batch_size_) {
        std::cerr << "Batch size " << input_images.size() << " exceeds maximum " << max_batch_size_ << std::endl;
        return false;
    }
    
    auto total_start = std::chrono::high_resolution_clock::now();
    
    int batch_size = input_images.size();
    int data_size = target_width_ * target_height_ * 3;
    
    // 异步处理 - 预处理图像数据到固定内存
    for (int i = 0; i < batch_size; ++i) {
        const cv::Mat& image = input_images[i];
        
        if (!image.isContinuous()) {
            std::cerr << "Image " << i << " data must be continuous" << std::endl;
            return false;
        }
        
        int channels = image.channels();
        int src_width = image.cols;
        int src_height = image.rows;
        size_t input_size = src_height * src_width * channels * sizeof(uint8_t);
        
        if (input_size > gpu_memory_pool_.per_image_size) {
            std::cerr << "Image " << i << " size exceeds memory pool capacity" << std::endl;
            return false;
        }
        
        // 复制到固定内存
        uint8_t* pinned_input_ptr = pinned_memory_pool_.host_data + i * pinned_memory_pool_.per_image_size;
        std::memcpy(pinned_input_ptr, image.data, input_size);
    }
    
    // 流水线式异步传输和处理
    for (int i = 0; i < batch_size; ++i) {
        const cv::Mat& image = input_images[i];
        int stream_idx = i % num_streams_;
        cudaStream_t current_stream = streams_[stream_idx];
        
        int channels = image.channels();
        int src_width = image.cols;
        int src_height = image.rows;
        size_t input_size = src_height * src_width * channels * sizeof(uint8_t);
        
        uint8_t* gpu_input_ptr = gpu_memory_pool_.device_data + i * gpu_memory_pool_.per_image_size;
        uint8_t* pinned_input_ptr = pinned_memory_pool_.host_data + i * pinned_memory_pool_.per_image_size;
        
        // 异步传输到GPU
        cudaMemcpyAsync(gpu_input_ptr, pinned_input_ptr, input_size, 
                       cudaMemcpyHostToDevice, current_stream);
        
        // 异步执行kernel
        CUDAKernel::resize_bilinear_and_normalize(
            gpu_input_ptr, src_width * channels, src_width,
            src_height, gpu_output + i * data_size, target_width_,
            target_height_, normalize_, current_stream);
    }
    
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start);
    
    std::cout << "Async batch preprocessing launched: " << batch_size << " images in " 
              << total_duration.count() << " ms" << std::endl;
    
    return true;
}
