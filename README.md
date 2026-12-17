# Smart Attendance System

## Overview
A Python and OpenCV mini-project that recognizes a registered user through a webcam and automatically logs attendance with date and timestamp to a CSV file.

---

## How It Works
```mermaid
graph LR
    A(["Webcam Frame"]) --> B["Haar Cascade\nFace Detection"]
    B --> C["Grayscale\n& Resize"]
    C --> D["LBPH Model\nPrediction"]
    D --> E{"Distance\nbelow 75?"}
    E -->|Yes| F[("Log to\nAttendance.csv")]
    E -->|No| G["Skip\n(Unknown)"]

    style A fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style B fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    style C fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    style D fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95
    style E fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    style F fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    style G fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
```

---

## Features
* **Automated Sample Capture:** Collects up to 50 grayscale face samples from the webcam into `dataset/`.
* **LBPH Model Training:** Generates a lightweight trained face model (`trainer.yml`) using `cv2.face`.
* **Real-Time Recognition & Logging:** Detects faces live and appends Name, Date, and Time to `Attendance.csv` once per run.
* **Quick Controls:** Press `Q` or `Esc` to close any webcam window cleanly.

---

## Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV (`opencv-contrib-python`), Haar Cascade, LBPH Face Recognizer
* **Data Logging:** CSV (`Attendance.csv`)

---

## Project Structure
* `attendance.py` – captures 50 grayscale face samples.
* `dataset/<user>/` – stores the captured face images.
* `train.py` – trains the LBPH face recognizer.
* `trainer.yml` – generated trained model.
* `recognize.py` – detects and recognizes the registered user, then records attendance.
* `Attendance.csv` – stores Name, Date, and Time.
* `requirements.txt` – required Python packages.

---

## Quick Start (Windows / VS Code)
1. **Set up virtual environment and install dependencies**
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(Note: `opencv-contrib-python` is required because it provides `cv2.face` and the LBPH recognizer.)*

2. **Run in order**
   ```bash
   python attendance.py   # Look at the webcam to capture up to 50 samples
   python train.py        # Generates trainer.yml
   python recognize.py    # Recognizes the registered user and logs attendance once per run
   ```

---

## Notes
* This version supports a single registered user.
* LBPH returns a distance score where **lower = closer match**. `THRESHOLD = 75` is a starting point and may need tuning for your lighting and camera.
* Built as an educational prototype (no liveness detection; sensitive to lighting, pose, and camera quality).
