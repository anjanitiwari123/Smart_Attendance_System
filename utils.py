import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from datetime import datetime
def read_image_from_bytes(file_bytes):
    file_array = np.frombuffer(
        file_bytes,
        dtype=np.uint8
    )
    image = cv2.imdecode(
        file_array,
        cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError("Invalid image")
    return image
def bgr_to_rgb(image):
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )
def validate_registration_input(
    name,
    roll_number,
    department
):
    if not name.strip():
        return False, "Name cannot be empty"
    if not roll_number.strip():
        return False, "Roll number cannot be empty"
    if not department.strip():
        return False, "Department cannot be empty"
    if not re.match(
        r"^[A-Za-z0-9\-/]+$",
        roll_number.strip()
    ):
        return False, "Invalid roll number"
    return True, ""
def validate_image_count(
    count,
    minimum=5,
    maximum=10
):
    if count < minimum:
        return False, f"Minimum {minimum} images required"
    if count > maximum:
        return False, f"Maximum {maximum} images allowed"
    return True, ""

def attendance_records_to_dataframe(records):
    return pd.DataFrame(
        [
            {
                "attendance_id": r.attendance_id,
                "student_id": r.student_id,
                "name": r.name,
                "date": r.date,
                "time": r.time,
                "status": r.status
            }
            for r in records
        ]
    )
def export_dataframe_to_csv(df, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    df.to_csv(
        output_path,
        index=False
    )
    return output_path
def get_today_date_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")