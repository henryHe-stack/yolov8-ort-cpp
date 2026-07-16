#pragma once // 防止重复包含
#include <opencv2/opencv.hpp>// 包含 OpenCV 头文件
#include <vector>// 包含 vector 容器头文件

struct PreProcessResult {
    std::vector<float> data;  // CHW 格式的 float 数据
    int original_width;
    int original_height;
    float scale;              // 缩放比例（用于还原坐标）
};

// YOLOv8 预处理：resize + BGR→RGB + HWC→CHW + 归一化
PreProcessResult preprocess_yolov8(const cv::Mat& image, int target_size = 640);