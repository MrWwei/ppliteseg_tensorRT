#include "trt_seg_model.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <string>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

int main() {
    // 定义输入和输出文件夹路径
    std::string input_folder = "/home/ubuntu/wtwei/TrainData/road_seg/images";  // 输入图片文件夹
    std::string output_folder = "output_results_pidnet_resize"; // 输出结果文件夹
    
    // 创建输出文件夹（如果不存在）
    mkdir(output_folder.c_str(), 0755);
    mkdir((output_folder + "/segmented").c_str(), 0755);
    mkdir((output_folder + "/blended").c_str(), 0755);
    
    // 使用工厂函数创建PPSeg推理对象
    auto ppseg = CreatePureTRTPPSeg();
    PPSegInitParameters params;
    params.model_path = "pidnet_resize.onnx"; // 替换为
    params.image_size = 1024; // 替换为实际模型输入尺寸
    if (!ppseg->Init(params)) {
        std::cerr << "Failed to initialize the segmentation model." << std::endl;
        return -1;
    }
    
    // 获取输入文件夹中的所有图片文件
    std::vector<std::string> image_paths;
    std::vector<std::string> image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"};
    
    DIR* dir = opendir(input_folder.c_str());
    if (dir == nullptr) {
        std::cerr << "Cannot open directory: " << input_folder << std::endl;
        return -1;
    }
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_type == DT_REG) { // 只处理常规文件
            std::string filename = entry->d_name;
            std::string file_path = input_folder + "/" + filename;
            
            // 获取文件扩展名
            size_t dot_pos = filename.find_last_of('.');
            if (dot_pos != std::string::npos) {
                std::string extension = filename.substr(dot_pos);
                std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
                
                // 检查是否为支持的图片格式
                if (std::find(image_extensions.begin(), image_extensions.end(), extension) != image_extensions.end()) {
                    image_paths.push_back(file_path);
                }
            }
        }
    }
    closedir(dir);
    
    if (image_paths.empty()) {
        std::cerr << "No image files found in folder: " << input_folder << std::endl;
        return -1;
    }
    
    std::cout << "Found " << image_paths.size() << " image(s) to process." << std::endl;
    
    // 处理每张图片
    for (size_t img_idx = 0; img_idx < image_paths.size(); ++img_idx) {
        std::cout << "Processing image " << (img_idx + 1) << "/" << image_paths.size() 
                  << ": " << image_paths[img_idx] << std::endl;
        
        // 读取输入图像
        cv::Mat img = cv::imread(image_paths[img_idx]);
        if (img.empty()) {
            std::cerr << "Failed to read image: " << image_paths[img_idx] << std::endl;
            continue;
        }
        
        std::vector<cv::Mat> input_images;
        for(int i = 0; i < 32; ++i) { // 假设每次只处理一张图片
            input_images.push_back(img);
        }
        std::vector<SegmentationResult> results;
        
        // 进行推理
        auto start_time = std::chrono::high_resolution_clock::now();
        if (!ppseg->Predict(input_images, results)) {
            std::cerr << "Failed to perform segmentation on: " << image_paths[img_idx] << std::endl;
            continue;
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end_time - start_time;
        std::cout << "Segmentation completed in " << duration.count() << " ms" << std::endl;
        
        // 处理和显示结果
        // for (size_t i = 0; i < results.size(); ++i) {
        //     const auto& res = results[i];
        //     cv::Mat label_map(1024, 1024, CV_8UC1, (void*)res.label_map.data());
        //     // 将原图调整到与分割结果相同的尺寸
        //     cv::Mat resized_img;
        //     cv::resize(input_images[i], resized_img, cv::Size(1024, 1024));
            
        //     // 创建彩色mask：浅绿色 (BGR格式: 绿色为主)
        //     cv::Mat colored_mask = cv::Mat::zeros(1024, 1024, CV_8UC3);
        //     // 设置浅绿色 (B=100, G=255, R=100)
        //     colored_mask.setTo(cv::Scalar(0, 0, 255), label_map > 0);
            
        //     // 将原图转换为3通道（如果不是的话）
        //     cv::Mat img_3channel;
        //     if (resized_img.channels() == 1) {
        //         cv::cvtColor(resized_img, img_3channel, cv::COLOR_GRAY2BGR);
        //     } else {
        //         img_3channel = resized_img.clone();
        //     }
            
        //     // 按权重叠加：原图权重0.7，mask权重0.3
        //     cv::Mat blended_result;
        //     cv::addWeighted(img_3channel, 0.4, colored_mask, 0.6, 0, blended_result);
            
        //     // 获取原始文件名（不包含路径和扩展名）
        //     std::string filename = image_paths[img_idx];
        //     size_t last_slash = filename.find_last_of('/');
        //     if (last_slash != std::string::npos) {
        //         filename = filename.substr(last_slash + 1);
        //     }
        //     size_t last_dot = filename.find_last_of('.');
        //     if (last_dot != std::string::npos) {
        //         filename = filename.substr(0, last_dot);
        //     }
            
        //     // 保存原始分割结果和叠加结果到指定文件夹
        //     std::string seg_path = output_folder + "/segmented/" + filename + "_seg.png";
        //     std::string blend_path = output_folder + "/blended/" + filename + "_blend.png";
            
        //     cv::imwrite(seg_path, label_map * 255.0);
        //     cv::imwrite(blend_path, blended_result);
            
        //     std::cout << "Saved results for " << filename << std::endl;
        // }
    }
    
    std::cout << "All images processed successfully!" << std::endl;
    releasePureTRTPPSeg(ppseg);
    return 0;
}