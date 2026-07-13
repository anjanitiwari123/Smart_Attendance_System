
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from database import Database
from detector import FaceDetector, FaceDetection
from recognition import FaceRecognizer, MatchResult

UNKNOWN_LABEL = "Unknown"
BOX_COLOR_KNOWN = (0, 200, 0)
BOX_COLOR_UNKNOWN = (0, 0, 220)
@dataclass
class FrameResult:
    detection: FaceDetection
    match: MatchResult
    label: str
    attendance_marked: bool
class AttendanceService:
    def __init__(
        self,
        db: Optional[Database] = None,
        detector: Optional[FaceDetector] = None,
        recognizer: Optional[FaceRecognizer] = None
    ):
        self.db = db or Database()
        self.db.initialize()
        self.detector = detector or FaceDetector()
        self.recognizer = recognizer or FaceRecognizer()
        self.refresh_gallery()
    def refresh_gallery(self):
        embeddings = self.db.get_all_embeddings()
        self.recognizer.load_gallery(
            embeddings
        )
        return len(embeddings)
    def process_frame(self, frame: np.ndarray):
        faces = self.detector.detect(frame)
        results = []
        for face in faces:
            crop = face.crop(
                frame,
                margin=0.15
            )
            if crop.size == 0:
                continue
            embedding = self.recognizer.get_embedding(
                crop
            )
            match = self.recognizer.match(
                embedding
            )
            label = UNKNOWN_LABEL
            marked = False
            if match.is_match and match.student_id is not None:
                student = self.db.get_student_by_id(
                    match.student_id
                )
                if student:
                    label = student.name
                marked = self.db.mark_attendance(
                    match.student_id
                )
            results.append(
                FrameResult(
                    detection=face,
                    match=match,
                    label=label,
                    attendance_marked=marked
                )
            )
        return results
    @staticmethod
    def draw_results(frame, results):
        annotated = frame.copy()
        for result in results:
            det = result.detection
            color = (
                BOX_COLOR_KNOWN
                if result.match.is_match
                else BOX_COLOR_UNKNOWN
            )
            cv2.rectangle(
                annotated,
                (det.x1, det.y1),
                (det.x2, det.y2),
                color,
                2
            )
            text = (
                f"{result.label} "
                f"{result.match.similarity:.2f}"
            )
            cv2.putText(
                annotated,
                text,
                (det.x1, max(0, det.y1-8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )
        return annotated
   