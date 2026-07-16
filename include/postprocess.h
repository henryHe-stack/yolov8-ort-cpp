#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "preprocess.h"

struct Detection
{
    int class_id;//类别ID
    float confidence;//置信度
    float cx, cy, w, h;//中心点坐标和宽高
};

//解析YOLOv8输出[1, 84, 8400]
std::vector<Detection> parse_yolov8_output(
    const std::vector<float>& output,
    int num_classes = 80,//类别数
    float conf_threshold = 0.25f//置信度阈值
);

//NMS(非极大值抑制)
std::vector<Detection>nms(
    std::vector<Detection>& detections,
    float iou_threshold = 0.45f//IOU阈值
);

//画检测狂并保存
void draw_detections(
    cv::Mat& image,
    const std::vector<Detection>& detections,
    const PreProcessResult& preprocess_info,
    int target_size = 640
);