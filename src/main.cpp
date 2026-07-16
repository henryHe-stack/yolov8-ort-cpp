#include <iostream>//包含输入输出库
#include <chrono>//包含时间库
#include <opencv2/opencv.hpp>
#include "preprocess.h"//包含预处理头文件
#include "inference.h"//包含推理头文件
#include "postprocess.h"

int main(int argc, char** argv) {
    // 参数设置
    std::string model_path = "models/yolov8n.onnx";
    std::string image_path = "inputs/test_person.jpg";
    std::string output_path = "outputs/result.jpg";
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    int target_size = 640;
    
    // 允许命令行覆盖
    if (argc >= 3) image_path = argv[1];
    if (argc >= 3) output_path = argv[2];
    
    std::cout << "=== YOLOv8 ONNX Runtime C++ 推理 ===" << std::endl;
    
    // 1. 加载模型
    auto start = std::chrono::high_resolution_clock::now();
    YOLOv8Inference infer(model_path);
    auto end = std::chrono::high_resolution_clock::now();
    double load_time = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "模型加载时间: " << load_time << " ms" << std::endl;
    
    // 2. 读取图片
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "错误: 无法读取图片 " << image_path << std::endl;
        return 1;
    }
    std::cout << "图片大小: " << image.cols << "x" << image.rows << std::endl;
    
    // 3. 预处理
    start = std::chrono::high_resolution_clock::now();
    auto preprocessed = preprocess_yolov8(image, target_size);
    end = std::chrono::high_resolution_clock::now();
    double pre_time = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "预处理时间: " << pre_time << " ms" << std::endl;
    
    // 4. 推理
    std::vector<int64_t> input_shape = {1, 3, target_size, target_size};
    start = std::chrono::high_resolution_clock::now();
    auto output = infer.run(preprocessed.data, input_shape);
    end = std::chrono::high_resolution_clock::now();
    double infer_time = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "推理时间: " << infer_time << " ms" << std::endl;
    std::cout << "输出大小: " << output.size() << std::endl;
    
    // 5. 后处理
    auto detections = parse_yolov8_output(output, 80, conf_threshold);
    std::cout << "原始检测框: " << detections.size() << " 个" << std::endl;
    
    auto final_detections = nms(detections, iou_threshold);
    std::cout << "NMS 后检测框: " << final_detections.size() << " 个" << std::endl;
    
    // 6. 画框保存
    draw_detections(image, final_detections, preprocessed, target_size);
    cv::imwrite(output_path, image);
    std::cout << "结果已保存: " << output_path << std::endl;
    
    // 7. 打印检测详情
    std::cout << "\n=== 检测结果 ===" << std::endl;
    for (const auto& det : final_detections) {
        // 这里可以打印类别名等
    }
    
    return 0;
}