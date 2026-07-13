from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "arcface_w600k_r50.onnx"

INPUT_SIZE = (112,112)

@dataclass
class MatchResult:
    student_id: Optional[int]  
    similarity: float          
    is_match: bool

class FaceRecognizer:
    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        similarity_threshold=0.45
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"ArcFace model not found: {model_path}"
            )
        self.similarity_threshold = similarity_threshold
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._gallery = []
   
    def _preprocess(self, face_image):
        resized = cv2.resize(face_image, INPUT_SIZE)
        rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
        )
        normalized = (
        rgb.astype(np.float32) - 127.5
        ) / 128.0
        chw = np.transpose(
        normalized,
        (2, 0, 1)
        )
        batched = np.expand_dims(
        chw,
        axis=0
        )
        return batched

    def get_embedding(self, face_image):
        if face_image is None or face_image.size == 0:
            raise ValueError("Face image is empty")
        input_tensor = self._preprocess(face_image)
        outputs = self.session.run(
        [self.output_name],
        {self.input_name: input_tensor}
        )

        embedding = outputs[0][0]
        return self._l2_normalize(embedding)
    
    @staticmethod
    def _l2_normalize(vector):
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
    
    def load_gallery(self, embeddings):
        self._gallery = []
        for sid, vec in embeddings:
            self._gallery.append(
            (sid, self._l2_normalize(vec))
            )
    def match(self, query_embedding):
        if not self._gallery:
            return MatchResult(
                student_id=None,
                similarity=0.0,
                is_match=False
            )
        best_student_id = None
        best_similarity = -1.0
        query_norm = self._l2_normalize(query_embedding)
        for student_id, gallery_embedding in self._gallery:
            similarity = float(
                np.dot(query_norm, gallery_embedding)

        )
            if similarity > best_similarity:
                best_similarity = similarity
                best_student_id = student_id

        is_match = best_similarity >= self.similarity_threshold
        return MatchResult(
        student_id=best_student_id if is_match else None,
        similarity=best_similarity,
        is_match=is_match
        )
