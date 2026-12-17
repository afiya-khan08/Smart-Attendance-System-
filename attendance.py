import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parent
SAVE_DIR = BASE / "dataset" / "Afiya"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Webcam could not be opened.")
count = 0
while count < 50:
    ok, frame = cam.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        count += 1
        cv2.imwrite(str(SAVE_DIR / f"{count}.jpg"), face)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        break
    cv2.putText(frame, f"Samples: {count}/50", (20,35), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,255,0), 2)
    cv2.imshow("Capture Afiya Face Samples", frame)
    if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
        break
cam.release()
cv2.destroyAllWindows()
print(f"Captured {count} images in {SAVE_DIR}")
