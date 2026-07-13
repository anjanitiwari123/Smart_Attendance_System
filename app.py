from datetime import datetime
import cv2
import pandas as pd
import streamlit as st

from database import Database
from register import RegistrationService
from attendance import AttendanceService
from utils import (
    read_image_from_bytes,
    bgr_to_rgb,
    attendance_records_to_dataframe,
    get_today_date_str,
)
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="🎓",
    layout="wide"
)
@st.cache_resource
def get_database():
    db = Database()
    db.initialize()
    return db
@st.cache_resource
def get_registration_service():
    return RegistrationService(
        db=get_database()
    )
@st.cache_resource
def get_attendance_service():
    return AttendanceService(
        db=get_database()
    )
def dashboard():
    st.title("🎓 Smart Attendance Dashboard")
    db = get_database()
    students = db.get_all_students()
    today = db.get_attendance_by_date(get_today_date_str())
    history = db.get_all_attendance()
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Registered Students",
        len(students)
    )
    c2.metric(
        "Present Today",
        len(today)
    )
    c3.metric(
        "Total Records",
        len(history)
    )
    if history:
        df = attendance_records_to_dataframe(history)
        daily = (
            df.groupby("date")
            .size()
            .reset_index(name="count")
        )

        st.bar_chart(
            daily.set_index("date")
        )
def register_student():
    st.title("📝 Register Student")
    if "images" not in st.session_state:
        st.session_state.images = []
    name = st.text_input("Name")
    roll = st.text_input("Roll Number")
    dept = st.text_input("Department")
    photo = st.camera_input("Capture Face")
    if photo:
        if st.button("Add Photo"):
            img = read_image_from_bytes(
                photo.getvalue()
            )
            st.session_state.images.append(img)
    files = st.file_uploader(
        "Upload Photos",
        type=["jpg","png","jpeg"],
        accept_multiple_files=True
    )
    if files and st.button("Add Uploaded Photos"):
        for f in files:
            img = read_image_from_bytes(
                f.getvalue()
            )
            st.session_state.images.append(img)
    count = len(st.session_state.images)
    st.write(
        f"Photos: {count}/10"
    )
    if count:
        cols = st.columns(5)
        for i,img in enumerate(st.session_state.images):
            cols[i%5].image(
                bgr_to_rgb(img)
            )
    if st.button("Register Student"):
        if count < 5:
            st.error(
                "Minimum 5 photos required"
            )
        else:
            service = get_registration_service()
            result = service.register_student(
                name,
                roll,
                dept,
                st.session_state.images
            )
            if result.success:
                get_attendance_service().refresh_gallery()
                st.success(result.message)
                st.session_state.images = []
                st.rerun()
            else:
                st.error(
                    result.message
                )
def attendance():
    st.title("📸 Start Attendance")
    service = get_attendance_service()
    start = st.checkbox("Start Camera")
    frame_box = st.empty()
    status_box = st.empty()
    if "last_marked" not in st.session_state:
            st.session_state.last_marked = ""
    if start:
        cap = cv2.VideoCapture(0)
        while start:
            ret, frame = cap.read()
            if not ret:
                break
            results = service.process_frame(frame)
            output = service.draw_results(frame, results)
            frame_box.image(
                bgr_to_rgb(output),
                channels="RGB"
            )
            for result in results:
                if result.attendance_marked:
                    if st.session_state.last_marked != result.label:
                        st.session_state.last_marked = result.label
                        status_box.success(
                            f"✅ {result.label.title()} is marked Present"
                        )
        cap.release()
def students():
    st.title("👥 Students")
    db = get_database()
    attendance_service = get_attendance_service()
    students = db.get_all_students()
    if not students:
        st.info("No registered students.")
        return
    for s in students:
        col1, col2 = st.columns([5, 1])
        with col1:
            st.write(
                f"**{s.name}** | Roll: {s.roll_number} | Department: {s.department}"
            )
        with col2:
            if st.button("🗑 Delete", key=f"delete_{s.student_id}"):
                db.delete_student(s.student_id)
                attendance_service.refresh_gallery()
                st.success(f"{s.name} deleted successfully!")
                st.rerun()
def history():
    st.title("📋 Attendance History")
    db=get_database()
    records=db.get_all_attendance()
    df=attendance_records_to_dataframe(records)
    st.dataframe(df)

def export_csv():
    st.title("⬇️ Export CSV")
    db=get_database()
    records=db.get_all_attendance()
    df=attendance_records_to_dataframe(records)

    csv=df.to_csv(
        index=False
    ).encode()

    st.download_button(
        "Download CSV",
        csv,
        "attendance.csv",
        "text/csv"
    )
pages={
    "Dashboard":dashboard,
    "Register":register_student,
    "Attendance":attendance,
    "Students":students,
    "History":history,
    "Export CSV":export_csv
}
def main():
    choice=st.sidebar.selectbox(
        "Menu",
        pages.keys()
    )

    pages[choice]()
if __name__=="__main__":
    main()