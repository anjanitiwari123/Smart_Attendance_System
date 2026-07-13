import sqlite3
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "attendance.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

@dataclass
class Student:
    student_id: int
    roll_number: str
    name: str
    department: str
    created_at: str

@dataclass
class AttendanceRecord:
    attendance_id: int
    student_id: int
    name: str
    date: str
    time: str
    status: str

class Database:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "PRAGMA foreign_keys = ON"
        )
        conn.row_factory = sqlite3.Row
        return conn
    def initialize(self):
        schema = SCHEMA_PATH.read_text(
            encoding="utf-8"
        )
        with self._connect() as conn:
            conn.executescript(schema)

    def add_student(self, name, roll_number, department):
        query = """
        INSERT INTO students
        (name, roll_number, department)
        VALUES (?, ?, ?)
        """
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    query,
                    (
                        name,
                        roll_number,
                        department
                    )
                )
                return cursor.lastrowid
        except sqlite3.IntegrityError:
            return None
        
    def get_student_by_id(self, student_id):
        query = """
        SELECT * FROM students
        WHERE student_id=?
        """
        with self._connect() as conn:
            row = conn.execute(
                query,
                (student_id,)
            ).fetchone()
        if row:
            return Student(
                row["student_id"],
                row["roll_number"],
                row["name"],
                row["department"],
                row["created_at"]
            )
        return None

    def get_student_by_roll_number(self, roll_number):
        query = """
        SELECT * FROM students
        WHERE roll_number=?
        """
        with self._connect() as conn:
            row = conn.execute(
                query,
                (roll_number,)
            ).fetchone()
        if row:
            return Student(
                row["student_id"],
                row["roll_number"],
                row["name"],
                row["department"],
                row["created_at"]
            )
        return None

    def get_all_students(self):
        query = """
        SELECT * FROM students
        ORDER BY name ASC
        """
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [
            Student(
                row["student_id"],
                row["roll_number"],
                row["name"],
                row["department"],
                row["created_at"]
            )
            for row in rows
        ]

    def delete_student(self, student_id):
        with self._connect() as conn:
        # Delete face embeddings
            conn.execute(
            """
            DELETE FROM face_embeddings
            WHERE student_id=?
            """,
            (student_id,)
            )
        # Delete attendance records
            conn.execute(
            """
            DELETE FROM attendance
            WHERE student_id=?
            """,
            (student_id,)
            )

        # Delete student
            conn.execute(
            """
            DELETE FROM students
            WHERE student_id=?
            """,
            (student_id,)
            )

    def add_face_embedding(self, student_id, embedding):
        embedding = embedding.astype(
            np.float32
        )
        query = """
        INSERT INTO face_embeddings
        (student_id, embedding, embedding_dim)
        VALUES (?, ?, ?)
        """
        with self._connect() as conn:
            cursor = conn.execute(
                query,
                (
                    student_id,
                    embedding.tobytes(),
                    len(embedding)
                )
            )
            return cursor.lastrowid
    def get_all_embeddings(self):
        query = """
        SELECT student_id,
        embedding,
        embedding_dim
        FROM face_embeddings
        """
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        result = []
        for row in rows:
            vector = np.frombuffer(
                row["embedding"],
                dtype=np.float32
            )
            result.append(
                (
                    row["student_id"],
                    vector
                )
            )
        return result

    def count_embeddings_for_student(self, student_id):
        query = """
        SELECT COUNT(*) as count
        FROM face_embeddings
        WHERE student_id=?
        """
        with self._connect() as conn:
            row = conn.execute(
                query,
                (student_id,)
            ).fetchone()
        return row["count"]

    def mark_attendance(
        self,
        student_id,
        status="Present"
    ):
        now = datetime.now()
        query = """
        INSERT INTO attendance
        (student_id,date,time,status)
        VALUES (?, ?, ?, ?)
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    query,
                    (
                        student_id,
                        now.strftime("%Y-%m-%d"),
                        now.strftime("%H:%M:%S"),
                        status
                    )
                )
            return True
        
        except sqlite3.IntegrityError:
            return False
        
    def get_all_attendance(self):
        query = """
        SELECT
        a.attendance_id,
        a.student_id,
        s.name,
        a.date,
        a.time,
        a.status
        FROM attendance a
        JOIN students s
        ON s.student_id=a.student_id
        ORDER BY a.date DESC, a.time DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [
            AttendanceRecord(
                row["attendance_id"],
                row["student_id"],
                row["name"],
                row["date"],
                row["time"],
                row["status"]
            )
            for row in rows
        ]

    def get_attendance_by_date(self, date_str):
        query = """
        SELECT
        a.attendance_id,
        a.student_id,
        s.name,
        a.date,
        a.time,
        a.status
        FROM attendance a
        JOIN students s
        ON s.student_id=a.student_id
        WHERE a.date=?
        ORDER BY a.time ASC
        """
        with self._connect() as conn:

            rows = conn.execute(
                query,
                (date_str,)
            ).fetchall()
        return [
            AttendanceRecord(
                row["attendance_id"],
                row["student_id"],
                row["name"],
                row["date"],
                row["time"],
                row["status"]
            )
            for row in rows
        ]
