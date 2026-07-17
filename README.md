# YOLOv8 ONNX Runtime C++ 推理项目

## 基本信息
- 作者：henry
- 时间：2026.06.24 - 2026.06.29
- 目标：从零搭建 YOLOv8 C++ ONNX Runtime 推理

## 环境信息
| 组件 | 版本 | 路径 |
|------|------|------|
| OS | Windows 11 | - |
| 编译器 | VS 2026 Build Tools (MSVC 14.51) | E:\Build tools for vs\root |
| CMake | 4.3 | E:\CMake |
| ONNX Runtime | 1.18.0 | C:\Users\henry\Desktop\onnxruntime-win-x64-1.18.0 |
| OpenCV | 5.0.0 | C:\Users\henry\Desktop\opencv\build |

## 核心流程
1. 预处理：resize（letterbox）→ BGR→RGB → HWC→CHW → 归一化
2. 推理：ONNX Runtime C++ API 加载模型并运行
3. 后处理：解析 [1, 84, 8400] 输出 → NMS → 画框

