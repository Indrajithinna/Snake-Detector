# Snake Detector: Real-Time Detection & Alert System

A computer vision-based project designed to detect snakes in real-time using YOLOv8, classify them (Venomous vs. Non-Venomous), and send automated alerts via WhatsApp.

---

## 📂 Project Structure

```text
Snake detector/
│
├── 🧠 Models & Training
│   ├── yolov8n.pt              # Base YOLOv8 nano model
│   ├── data.yaml               # Dataset configuration (relative paths)
│   ├── ModelTrain.py           # Training script for YOLOv8
│   └── runs/                   # YOLO training logs and weights (best.pt, last.pt)
│
├── 🛰️ Detection Scripts
│   ├── Alert_System.py        # Webcam detection with Selenium WhatsApp module
│   ├── AlertSystem.py         # Video file detection with PyWhatKit module
│   └── detection.py           # Core detection and classification script
│
├── ⚙️ Utilities & Dependencies
│   ├── chromedriver.exe       # Selenium WebDriver for WhatsApp Web
│   ├── alarm.mp3              # Audio alert sound
│   └── chromedriver-win64/    # Chrome driver backup/extras
│
├── 📊 Data & Results
│   ├── Dataset/               # Primary training dataset
│   ├── DataSets/              # Secondary dataset/backups
│   ├── DetectedSnakes/        # Log of detected snake images
│   ├── ImageDetected/         # Secondary log folder for alerts
│   ├── videos/                # Input/Output processed videos
│   └── snake_alerts/          # Log folder for alert records
└── 📄 README.md               # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. Install the following libraries:
```bash
pip install ultralytics opencv-python selenium pywhatkit playsound
```

### 2. Detection Modes

#### **A. Real-Time Webcam / IP Webcam (with Selenium Alert)**
This script captures video from your default webcam or a mobile IP Webcam and triggers WhatsApp alerts.
- **Script:** `Alert_System.py`
- **Requires:** `chromedriver.exe` (included) and manual login to WhatsApp Web on the first run.
- **Mobile IP Webcam Support:**
  - Install an app like **IP Webcam** (Android) or **iVCam** (iOS).
  - Connect your phone and PC to the same Wi-Fi.
  - Start the server on the app and get the URL (e.g., `http://192.168.1.5:8080/video`).
  - Update the `cap = cv2.VideoCapture(0)` line in `Alert_System.py` to `cap = cv2.VideoCapture("YOUR_IP_URL")`.

#### **B. Video Processing (with PyWhatKit Alert)**
Processes stored video files and sends background WhatsApp messages.
- **Script:** `AlertSystem.py`
- **Setup:** Place videos in the `videos/` folder and update the filename in the script.

#### **C. 🆕 Web Dashboard (Smart Monitor)**
The ultimate control center for snake detection.
- **Script:** `dashboard.py`
- **Run Command:** `streamlit run dashboard.py`
- **New Features:** 
  - **📊 Analytics Tab:** View graphs of snake activity by hour.
  - **📱 Telegram Alerts:** Receive instant photos on your phone (configure in Settings tab).
  - **Live Monitor:** Real-time feed with audio alarms.

#### **D. Basic Detection & Classification**
A standalone script to detect and categorize snakes as Venomous or Non-Venomous.
- **Script:** `detection.py`

---

## 🔐 Privacy & Security
- **Phone Numbers:** All hardcoded phone numbers have been masked in the scripts (e.g., `+91XXXXXXXXXX`). Please update these variables in the scripts with your target contact number.
- **Logs:** Personal data in history logs has been anonymized.

---

## 🛠️ Configuration
- **Model Paths:** All scripts are pre-configured with relative paths to find `runs/detect/train/weights/last.pt`.
- **Target Contact:** Edit `whatsapp_contact_name` in `Alert_System.py` or the phone number string in `AlertSystem.py`.

---

## 📧 Support
For any issues, queries, or feature requests, contact:
**Indrajith Inna** - [indrajithinna@gmail.com](mailto:indrajithinna@gmail.com)

---

## 📜 Acknowledgments
- **YOLOv8** by Ultralytics for the detection engine.
- **OpenCV** for real-time video processing.
- **Selenium & PyWhatKit** for the communication bridge.
