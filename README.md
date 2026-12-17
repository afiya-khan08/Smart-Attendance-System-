# Smart Attendance System – Single User

A Python/OpenCV mini-project that recognizes one registered user (Afiya) through a webcam and records attendance in a CSV file.

## Files
- `attendance.py` – captures 50 grayscale face samples.
- `dataset/Afiya/` – stores the captured face images.
- `train.py` – trains the LBPH face recognizer.
- `trainer.yml` – generated trained model.
- `recognize.py` – detects and recognizes Afiya, then records attendance.
- `Attendance.csv` – stores Name, Date and Time.
- `requirements.txt` – required Python packages.

## Setup (Windows / VS Code terminal)
```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
`opencv-contrib-python` is essential because it provides `cv2.face` and the LBPH recognizer.

## Run in this order
1. `python attendance.py` – look at the webcam; capture up to 50 face samples.
2. `python train.py` – creates `trainer.yml`.
3. `python recognize.py` – recognizes Afiya and appends one attendance row per run.

Press Q or Esc to close each webcam window.

## How it works
1. Webcam reads a live frame.
2. Haar Cascade detects the face.
3. The face is converted to grayscale and resized.
4. LBPH compares it with the trained face model.
5. If label 0 is predicted and its distance is below the threshold, the system recognizes Afiya.
6. Name, date and time are written to `Attendance.csv` once per program run.

## Notes
- This version supports only one registered user: Afiya.
- LBPH returns a distance; lower generally means a closer match. `THRESHOLD = 75` is only a starting point and may need testing/tuning for your lighting and camera.
- This is an educational prototype, not secure identity verification. It has no liveness detection and can be affected by lighting, pose and camera quality.
- Keep face images and model files private.
