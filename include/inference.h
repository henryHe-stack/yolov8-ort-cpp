#pragma once
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>

class YOLOv8Inference {
public:
    YOLOv8Inference(const std::string& model_path);
    std::vector<float> run(const std::vector<float>& input_data,
                           const std::vector<int64_t>& input_shape);

private:
    Ort::Env env_;
    Ort::Session* session_;
    Ort::SessionOptions session_options_;
    std::string input_name_;
    std::string output_name_;
};