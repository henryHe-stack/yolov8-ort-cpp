#include "inference.h"//包含推理头文件
#include <iostream>//包含输入输出流头文件

YOLOv8Inference::YOLOv8Inference(const std::string& model_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "YOLOv8") {
    
    session_options_.SetIntraOpNumThreads(1);
    
    // 加载模型（Windows上ORT用wchar_t路径）
    std::wstring wide_path(model_path.begin(), model_path.end());
    session_ = new Ort::Session(env_, wide_path.c_str(), session_options_);
    
    // 获取输入输出名称
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
    
    std::cout << "模型加载成功!" << std::endl;
    std::cout << "输入名: " << input_name_ << std::endl;
    std::cout << "输出名: " << output_name_ << std::endl;
}

std::vector<float> YOLOv8Inference::run(
    const std::vector<float>& input_data,
    const std::vector<int64_t>& input_shape) {
    
    // 创建输入 tensor
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);
    
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, 
        const_cast<float*>(input_data.data()), 
        input_data.size(),
        input_shape.data(), 
        input_shape.size());
    
    // 运行推理
    const char* input_names[] = { input_name_.c_str() };
    const char* output_names[] = { output_name_.c_str() };
    
    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names, &input_tensor, 1,
        output_names, 1);
    
    // 获取输出
    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto output_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    size_t output_size = output_info.GetElementCount();
    
    std::vector<float> result(output_data, output_data + output_size);
    return result;
}