#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cuda_runtime_api.h>
#include <memory>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <future>
#include "preprocess_kernel.cuh"

class Preprocessor {
public:
    Preprocessor();
    ~Preprocessor();

    // 初始化预处理器
    bool Init(int target_width, int target_height, 
              const std::vector<float>& mean = {0.485, 0.456, 0.406},
              const std::vector<float>& std = {0.229, 0.224, 0.225},
              int max_batch_size = 32,
              int num_streams = 4);

    // CUDA预处理接口 - 优化版本支持流并行
    bool PreprocessCuda(const std::vector<cv::Mat>& input_images, float* gpu_output);
    
    // 异步预处理接口
    bool PreprocessCudaAsync(const std::vector<cv::Mat>& input_images, float* gpu_output);

    // 设置CUDA流
    void SetStream(cudaStream_t stream) { stream_ = stream; }
    
    // 获取CUDA流（用于外部同步）
    const std::vector<cudaStream_t>& GetStreams() const { return streams_; }
    
    // 预分配内存
    bool PreallocateMemory(int max_batch_size, int max_image_size);

private:
    // 预处理参数
    int target_width_ = 1024;
    int target_height_ = 1024;
    std::vector<float> mean_;
    std::vector<float> std_;
    int max_batch_size_ = 32;
    int num_streams_ = 4;
    
    // CUDA相关 - 多流支持
    std::vector<cudaStream_t> streams_;
    cudaStream_t default_stream_;
    cudaStream_t stream_;
    
    // GPU内存池 - 预分配内存减少分配开销
    struct MemoryPool {
        uint8_t* device_data = nullptr;
        size_t total_size = 0;
        size_t per_image_size = 0;
        int max_images = 0;
    };
    MemoryPool gpu_memory_pool_;
    
    // 固定内存用于异步传输
    struct PinnedMemoryPool {
        uint8_t* host_data = nullptr;
        size_t total_size = 0;
        size_t per_image_size = 0;
        int max_images = 0;
    };
    PinnedMemoryPool pinned_memory_pool_;
    
    // 归一化参数
    CUDAKernel::Norm normalize_;
    
    // 线程池相关
    class ThreadPool {
    public:
        ThreadPool(size_t num_threads);
        ~ThreadPool();
        
        template<typename F, typename... Args>
        auto enqueue(F&& f, Args&&... args) -> std::future<typename std::result_of<F(Args...)>::type> {
            using return_type = typename std::result_of<F(Args...)>::type;
            
            auto task = std::make_shared<std::packaged_task<return_type()>>(
                std::bind(std::forward<F>(f), std::forward<Args>(args)...)
            );
            
            std::future<return_type> res = task->get_future();
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                if (stop_) {
                    throw std::runtime_error("enqueue on stopped ThreadPool");
                }
                tasks_.emplace([task]() { (*task)(); });
            }
            condition_.notify_one();
            return res;
        }
        
        void shutdown();
        
    private:
        std::vector<std::thread> workers_;
        std::queue<std::function<void()>> tasks_;
        std::mutex queue_mutex_;
        std::condition_variable condition_;
        bool stop_;
    };
    
    std::unique_ptr<ThreadPool> thread_pool_;
    
    // 内部辅助函数
    bool InitializeMemoryPools(int max_batch_size, int max_image_size);
    void CleanupMemoryPools();
    size_t GetMaxImageSize() const;
};
