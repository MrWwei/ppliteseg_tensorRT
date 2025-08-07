#include "trt_seg_model.h"
#include <iostream>
#include <vector>
#include <filesystem>

int main() {
    // 使用工厂函数创建PPSeg推理对象
    auto ppseg = CreatePureTRTPPSeg();
    PPSegInitParameters params;
    params.model_path = "ppseg_model.onnx"; // 替换为
    params.image_size = 1024; // 替换为实际模型输入尺寸
    if (!ppseg->Init(params)) {
        std::cerr << "Failed to initialize the segmentation model." << std::endl;
        return -1;
    }
    // 读取输入图像
    std::vector<cv::Mat> input_images;
    cv::Mat img = cv::imread("test.jpg"); // 替换为实际图像路径
    if (img.empty()) {
        std::cerr << "Failed to read input image." << std::endl;
        return -1;
    }
    input_images.push_back(img);
    // 进行推理
    std::vector<SegmentationResult> results;
    if (!ppseg->Predict(input_images, results)) {
        std::cerr << "Failed to perform segmentation." << std::endl;
        return -1;
    }
    // 处理和显示结果
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& res = results[i];
        cv::Mat label_map(1024, 1024, CV_8UC1, (void*)res.label_map.data()); // 替换为实际尺寸
        // cv::applyColorMap(label_map * 10, label_map, cv::COLORMAP_JET); // 简单可视化
        cv::imwrite("segmented_result_" + std::to_string(i) + ".png", label_map*255.0);
    }
    return 0;
}