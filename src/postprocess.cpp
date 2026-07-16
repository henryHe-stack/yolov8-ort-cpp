#include "postprocess.h"//包含后处理头文件
#include "preprocess.h"//包含预处理头文件
#include <algorithm>//包含算法库
#include <iostream>//包含输入输出库

const char* COCO_CLASSES[] = {//包含COCO类别名称
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

std::vector<Detection> parse_yolov8_output(
    const std::vector<float>& output,
    int num_classes,
    float conf_threshold){

    int num_boxes = 8400;
    int num_values = num_boxes * (4 + num_classes);

    std::vector<Detection> detections;

    for(int i = 0; i < num_boxes; i++)
    {
        float cx = output[i];
        float cy = output[i + num_boxes];
        float w = output[i + 2 * num_boxes];
        float h = output[i + 3 * num_boxes];

        float max_conf = 0;
        int max_class = 0;
        for(int c = 0; c < num_classes; c++)
        {
            float conf = output[i + (4 + c) * num_boxes];
            if(conf > max_conf)
            {
                max_conf = conf;
                max_class = c;
            }
        }
        if(max_conf >= conf_threshold)
        {
            detections.push_back({max_class, max_conf, cx, cy, w, h});
        }
    }
    return detections;
}

float compute_iou(const Detection& a, const Detection& b){
    float x1 = std::max(a.cx - a.w / 2, b.cx - b.w / 2);
    float y1 = std::max(a.cy - a.h / 2, b.cy - b.h / 2);
    float x2 = std::min(a.cx + a.w / 2, b.cx + b.w / 2);
    float y2 = std::min(a.cy + a.h / 2, b.cy + b.h / 2);

    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = a.w * a.h;
    float area_b = b.w * b.h;
    float union_area = area_a + area_b - intersection;

    return (union_area > 0 ) ? (intersection / union_area) : 0;
}

std::vector<Detection>nms(
    std::vector<Detection>& detections,
    float iou_threshold){

    std::sort(detections.begin(), detections.end(),
        [](const Detection& a, const Detection& b){
            return a.confidence > b.confidence;
        });

    std::vector<bool> suppressed(detections.size(), false);
    std::vector<Detection> result;

    for(int i = 0; i < detections.size(); i++){
        if(suppressed[i]) continue;
        result.push_back(detections[i]);

        for(int j = i + 1; j < detections.size();j++){
            if(suppressed[j])continue;
            if(detections[i].class_id == detections[j].class_id){
                if(compute_iou(detections[i], detections[j])>iou_threshold){
                    suppressed[j] = true;
                }
            }
        }
    }
    
    return result;
}

void draw_detections(
    cv::Mat& image,
    const std::vector<Detection>& detections,
    const PreProcessResult& preprocess_info,
    int target_size){

        for(const auto& det : detections){
            int x1 = (int)((det.cx - det.w/2) / preprocess_info.scale);
            int y1 = (int)((det.cy - det.h/2) / preprocess_info.scale);
            int x2 = (int)((det.cx + det.w/2) / preprocess_info.scale);
            int y2 = (int)((det.cy + det.h/2) / preprocess_info.scale);

            x1 = std::max(0, std::min(x1, image.cols - 1));
            y1 = std::max(0, std::min(y1, image.rows - 1));
            x2 = std::max(0, std::min(x2, image.cols - 1));
            y2 = std::max(0, std::min(y2, image.rows - 1));

            cv::rectangle(image, cv::Point(x1, y1), cv::Point(x2, y2),
                cv::Scalar(0, 255, 9), 2);

            std::string label = std::string(COCO_CLASSES[det.class_id])
                + " " + std::to_string(det.confidence).substr(0, 4);
            int baseline = 0;
            cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                0.5, 1, &baseline);
            y1 = std::max(y1, label_size.height + 5);
            cv::rectangle(
                image, cv::Point(x1, y1 - label_size.height - 5),
                cv::Point(x1 + label_size.width, y1),
                cv::Scalar(0, 255, 0), -1);
            cv::putText(image, label, cv::Point(x1, y1 - 3),
        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        }
    }