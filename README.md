# Smart Attendance System

## Overview
A Python and OpenCV mini-project that recognizes a registered user through a webcam and automatically logs attendance with date and timestamp to a CSV file.

---

## How It Works
```mermaid
graph TD
    subgraph S1 [1. Input & Pre-Processing]
        A([Webcam Live Frame]) --> B[Haar Cascade Face Detection]
        B --> C[Convert to Grayscale & Resize]
    end

    subgraph S2 [2. Recognition]
        C --> D[LBPH Face Recognizer]
        D --> E{Label 0 & Distance below 75?}
    end

    subgraph S3 [3. Attendance Logging]
        E -->|Yes| F[Match Confirmed: Registered User]
        F --> G[(Append Name, Date & Time to Attendance.csv)]
        E -->|No| H[Unknown Face - Skip Logging]
    end

    style A fill:#1e293b,stroke:#475569,color:#f8fafc
    style B fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style C fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style D fill:#1e1b4b,stroke:#818cf8,color:#f8fafc
    style E fill:#312e81,stroke:#a5b4fc,color:#f8fafc
    style F fill:#064e3b,stroke:#34d399,color:#ecfdf5
    style G fill:#065f46,stroke:#10b981,color:#ecfdf5
    style H fill:#4c0519,stroke:#fb7185,color:#fff1f2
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
