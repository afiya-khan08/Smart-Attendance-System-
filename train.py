import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "Afiya"
if not hasattr(cv2, "face"):
    raise RuntimeError("Install opencv-contrib-python; cv2.face is required.")
images, labels = [], []
for p in sorted(DATA.glob("*.jpg")):
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        images.append(cv2.resize(img, (200, 200)))
        labels.append(0)  # Label 0 = Afiya
if not images:
    raise RuntimeError("No face images found. Run attendance.py first.")
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images, np.array(labels, dtype=np.int32))
model.save(str(BASE / "trainer.yml"))
print(f"Training completed. {len(images)} images used. Saved trainer.yml")
