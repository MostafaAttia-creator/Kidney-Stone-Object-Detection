import base64
import io
import cv2
from PIL import Image
from ultralytics import YOLO


class KidneyStonePredictor:
    def __init__(self, model_path: str = "models/best.pt"):
        self.model = YOLO(model_path)

    def predict(self, image: Image.Image, conf: float = 0.25):
        results = self.model.predict(source=image, conf=conf, verbose=False)
        result = results[0]

        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                confidence = round(float(box.conf[0].item()), 4)
                class_id = int(box.cls[0].item())
                label = result.names.get(class_id, str(class_id))
                detections.append(
                    {
                        "label": label,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        annotated_pil = Image.fromarray(annotated_rgb)

        buffer = io.BytesIO()
        annotated_pil.save(buffer, format="PNG")
        encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "count": len(detections),
            "detections": detections,
            "annotated_image": f"data:image/png;base64,{encoded_image}",
        }