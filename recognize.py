import cv2
import csv
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL = BASE / "trainer.yml"
CSV_FILE = BASE / "Attendance.csv"
NAME = "Afiya"
THRESHOLD = 75  # LBPH distance: lower is a closer match

if not hasattr(cv2, "face"):
    raise RuntimeError("Install opencv-contrib-python; cv2.face is required.")
if not MODEL.exists():
    raise FileNotFoundError("trainer.yml missing. Run train.py first.")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(MODEL))
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Webcam could not be opened.")

marked = False
print("Attendance CSV:", CSV_FILE)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label, distance = recognizer.predict(face)
        match = label == 0 and distance < THRESHOLD
        color = (0,255,0) if match else (0,0,255)
        text = f"{NAME} - Recognized" if match else "Unknown"
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, text, (x, max(y-10, 25)), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
        cv2.putText(frame, f"LBPH distance: {distance:.1f}", (20,30), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
        if match and not marked:
            now = datetime.now()
            new_file = not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0
            with CSV_FILE.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(["Name", "Date", "Time"])
                writer.writerow([NAME, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
            marked = True
            print(f"Attendance marked for {NAME} at {now:%Y-%m-%d %H:%M:%S}")
    if marked:
        cv2.putText(frame, "Attendance saved", (20,65), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,0), 2)
    cv2.imshow("Smart Attendance System - Single User", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break
cam.release()
cv2.destroyAllWindows()
