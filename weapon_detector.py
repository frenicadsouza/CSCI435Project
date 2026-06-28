from ultralytics import YOLO

model = YOLO("models/weapon_model.pt")

def detect_weapon(frame):

    results = model(frame)

    detections = []

    for result in results:

        for box in result.boxes:

            conf = float(box.conf[0])

            if conf > 0.5:

                detections.append({
                    "confidence": round(conf * 100, 2)
                })

    return detections