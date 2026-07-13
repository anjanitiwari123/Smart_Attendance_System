from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from database import Database
from detector import FaceDetector
from recognition import FaceRecognizer
from utils import validate_registration_input, validate_image_count
MIN_VALID_EMBEDDINGS = 3

@dataclass
class RegistrationResult:
    success: bool
    message: str
    student_id: Optional[int] = None
    embeddings_stored: int = 0
    rejected_images: list[str] = field(default_factory=list)

class RegistrationService:
    def __init__(
        self,
        db=None,
        detector=None,
        recognizer=None
    ):
        self.db = db or Database()
        self.db.initialize()
        self.detector = detector or FaceDetector()
        self.recognizer = recognizer or FaceRecognizer()

    def register_student(
        self,
        name: str,
        roll_number: str,
        department: str,
        images: list[np.ndarray]
    ):
        is_valid, error = validate_registration_input(
            name,
            roll_number,
            department
        )
        if not is_valid:
            return RegistrationResult(
                False,
                error
            )
        is_valid, error = validate_image_count(
            len(images)
        )
        if not is_valid:
            return RegistrationResult(
                False,
                error
            )
        if self.db.get_student_by_roll_number(
            roll_number.strip()
        ):
            return RegistrationResult(
                False,
                f"Roll number '{roll_number}' already registered."
            )
        student_id = self.db.add_student(
            name.strip(),
            roll_number.strip(),
            department.strip()
        )
        if student_id is None:
            return RegistrationResult(
                False,
                "Failed to create student record."
            )
        rejected = []
        stored_count = 0
        for idx, image in enumerate(images):
            try:
                faces = self.detector.detect(image)
            except ValueError:
                rejected.append(
                    f"Image {idx+1}: invalid image"
                )
                continue
            if len(faces) == 0:
                rejected.append(
                    f"Image {idx+1}: no face detected"
                )
                continue
            if len(faces) > 1:
                rejected.append(
                    f"Image {idx+1}: multiple faces detected"
                )
                continue
            face_crop = faces[0].crop(
                image,
                margin=0.15
            )
            try:
                embedding = self.recognizer.get_embedding(
                    face_crop
                )
            except ValueError:
                rejected.append(
                    f"Image {idx+1}: embedding failed"
                )
                continue
            self.db.add_face_embedding(
                student_id,
                embedding
            )
            stored_count += 1
        if stored_count < MIN_VALID_EMBEDDINGS:
            self.db.delete_student(
                student_id
            )
            return RegistrationResult(
                False,
                f"Only {stored_count} valid images found. Registration cancelled.",
                rejected_images=rejected
            )
        return RegistrationResult(
            True,
            f"Registered {name} successfully.",
            student_id=student_id,
            embeddings_stored=stored_count,
            rejected_images=rejected
        )