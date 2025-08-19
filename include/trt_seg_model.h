#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>
#include <string>
#include "model_builder.h"
// #include "preprocessor.h"
// #include "postprocessor.h"

struct SegmentationResult {
    std::vector<uint8_t> label_map;          // 分割标签图 1024x1024
};

struct PPSegInitParameters {
    std::string model_path;          // 模型文件路径
    int image_size = 1024;                   
};

// 纯虚基类接口
class PureTRTPPSeg {
public:
    virtual ~PureTRTPPSeg() = default;
    
    // 初始化方法
    virtual bool Init(const PPSegInitParameters& params) = 0;
    
    // 推理接口
    virtual bool Predict(const std::vector<cv::Mat>& input_images, 
                         std::vector<SegmentationResult>& results) = 0;
    
};

// 工厂函数，用于创建实现类实例
std::unique_ptr<PureTRTPPSeg> CreatePureTRTPPSeg();
bool releasePureTRTPPSeg(std::unique_ptr<PureTRTPPSeg>& ppseg);

