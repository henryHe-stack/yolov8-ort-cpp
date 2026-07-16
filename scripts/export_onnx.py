from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.export(
    format = "onnx",
    imgsz = 640,
    simplify = True,
    opset = 11,
    dynamic = False
)

print("导出完成：yolov8n.onnx")
