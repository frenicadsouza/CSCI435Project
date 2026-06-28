from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="weapon_detection/data.yaml",
    epochs=25,
    imgsz=640
)