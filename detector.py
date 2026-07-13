
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "yolov8n-face.pt"

@dataclass
class FaceDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    def crop(self, image: np.ndarray, margin: float = 0.0) -> np.ndarray:
        h, w = image.shape[:2]
        box_w, box_h = self.x2 - self.x1, self.y2 - self.y1

        x1 = max(0, int(self.x1 - box_w * margin))
        y1 = max(0, int(self.y1 - box_h * margin))
        x2 = min(w, int(self.x2 + box_w * margin))
        y2 = min(h, int(self.y2 + box_h * margin))
        return image[y1:y2, x1:x2]
class FaceDetector:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, confidence_threshold=0.5):
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.confidence_threshold = confidence_threshold
        self.model = YOLO(str(model_path))
    def detect(self, image):
        if image is None or image.size == 0:
            raise ValueError("Image is empty")
        results = self.model.predict(image, conf=self.confidence_threshold, verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])

                detections.append(
                    FaceDetection(
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                        confidence,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)

        return detections
    
    
