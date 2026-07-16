#include "preprocess.h"// 包含预处理头文件

PreProcessResult preprocess_yolov8(const cv::Mat& image, int target_size) 
{
    PreProcessResult result;
    result.original_width = image.cols;
    result.original_height = image.rows;

    // 1. resize（保持长宽比，短边对齐到 target_size）
    cv::Mat resized;
    float scale = std::min(
        static_cast<float>(target_size) / image.cols,
        static_cast<float>(target_size) / image.rows
    );
    result.scale = scale;
    
    int new_w = static_cast<int>(image.cols * scale);
    int new_h = static_cast<int>(image.rows * scale);
    cv::resize(image, resized, cv::Size(new_w, new_h));

    // 2. 填充到 target_size x target_size（letterbox）
    cv::Mat padded = cv::Mat::zeros(target_size, target_size, CV_8UC3);
    int pad_x = (target_size - new_w) / 2;
    int pad_y = (target_size - new_h) / 2;
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

    // 3. BGR → RGB
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    // 4. HWC → CHW + 归一化 (0-255 → 0.0-1.0)
    result.data.resize(3 * target_size * target_size);
    float* data = result.data.data();

    for (int c = 0; c < 3; c++) {
        for (int h = 0; h < target_size; h++) {
            for (int w = 0; w < target_size; w++) {
                int src_idx = (h * target_size + w) * 3 + c;
                int dst_idx = c * target_size * target_size + h * target_size + w;
                data[dst_idx] = rgb.data[src_idx] / 255.0f;
            }
        }
    }

    return result;
}