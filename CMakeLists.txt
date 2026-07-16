cmake_minimum_required(VERSION 3.10)# 最小版本要求
project(YOLOv8_ONNXRuntime_CPP)# 项目名称

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 解决MSVC中文编码问题（UTF-8源文件 + 系统GBK终端）
if(MSVC)
    add_compile_options(/utf-8 /wd4819)
endif()

# ========== 依赖路径（根据你的实际环境修改）==========
set(ONNXRUNTIME_DIR "C:/Users/henry/Desktop/onnxruntime-win-x64-1.18.0")# ONNX Runtime路径
set(OpenCV_DIR "C:/Users/henry/Desktop/opencv/build")# OpenCV路径

# ========== 头文件 ==========
include_directories(# 头文件路径
    ${ONNXRUNTIME_DIR}/include# ONNX Runtime头文件路径
    ${OpenCV_DIR}/include# OpenCV头文件路径
    include# 项目头文件路径
)

# ========== 库文件 ==========
link_directories(# 库文件路径
    ${ONNXRUNTIME_DIR}/lib# ONNX Runtime库文件路径
    ${OpenCV_DIR}/x64/vc16/lib# OpenCV库文件路径
)

# ========== 源文件 ==========
add_executable(yolov8_infer# 可执行文件名称
    src/main.cpp
    src/inference.cpp
    src/preprocess.cpp
    src/postprocess.cpp
)

# ========== 链接库 ==========
target_link_libraries(yolov8_infer
    onnxruntime
    opencv_world500
)
