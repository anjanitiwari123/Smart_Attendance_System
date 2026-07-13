# Smart Face Recognition Attendance System

A real-time attendance system that automatically recognizes students through a webcam and records attendance without manual intervention.

The recognition pipeline uses **YOLOv8n-face** for face detection, **ArcFace** for feature extraction, and **SQLite** for storing student information and face embeddings.

---

## Features

- Real-time face detection
- Face recognition using ArcFace embeddings
- Automatic attendance marking
- Duplicate attendance prevention
- Student registration
- Attendance history
- CSV export
- Streamlit-based dashboard
- SQLite database for persistent storage

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Face Detection | YOLOv8n-face |
| Face Recognition | ArcFace (InsightFace) |
| Inference Engine | ONNX Runtime |
| Computer Vision | OpenCV |
| Web Interface | Streamlit |
| Database | SQLite |
| Data Processing | NumPy, Pandas |

---

## Project Structure

```
FaceAttendance/
├── app.py
├── attendance.py
├── register.py
├── detector.py
├── recognition.py
├── database.py
├── utils.py
├── download_models.sh
├── requirements.txt
├── models/
├── database/
└── assets/
```

---

## Module Overview

- **app.py** – Streamlit application interface
- **attendance.py** – Live attendance workflow
- **register.py** – Student registration process
- **detector.py** – Face detection using YOLOv8n-face
- **recognition.py** – Face embedding generation and similarity matching
- **database.py** – Database operations
- **utils.py** – Shared utility functions

---

## Installation

```bash
git clone <repository-url>
cd FaceAttendance

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

bash download_models.sh

streamlit run app.py
```

---

## Database

The application creates the database automatically during the first execution.

The database contains three tables:

- **students**
- **face_embeddings**
- **attendance**

Each attendance record is unique for a student on a given date, preventing duplicate entries.

---

## Recognition Pipeline

1. Detect faces using YOLOv8n-face.
2. Generate a 512-dimensional ArcFace embedding.
3. Compare the embedding with stored embeddings using cosine similarity.
4. Mark attendance when the similarity score exceeds the configured threshold.

---

## Testing

Each module can be executed independently.

```bash
python database.py
python detector.py
python recognition.py
python register.py
python attendance.py
```

---

## Limitations

- Webcam access is available only on the local machine.
- Recognition accuracy depends on the similarity threshold.
- Registration accepts only one face per image.
- ArcFace model weights are intended for non-commercial research use.

---

## Future Improvements

- Multi-camera support
- Cloud database integration
- Face anti-spoofing
- Email notifications
- Web-based deployment
- Analytics dashboard

---

## License

This project is intended for educational and research purposes.