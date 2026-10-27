# Snake Detector: Complete Line-by-Line Codebase Explanation
**Course:** Deep Learning (BCS714A)  
**System:** Real-Time Snake Detection and Classification System

---

## Table of Contents
1. [ModelTrain.py (Model Training & Transfer Learning)](#1-modeltrainpy)
2. [detection.py (Core Video Detection & Classification)](#2-detectionpy)
3. [validate_model.py (Model Accuracy & mAP Validation)](#3-validatemodelpy)
4. [Alert_System.py (Webcam + Selenium WhatsApp Alert)](#4-alert_systempy)
5. [AlertSystem.py (Video + PyWhatKit Alert)](#5-alertsystempy)
6. [get_chat_id.py (Telegram Bot Integration Helper)](#6-get_chat_idpy)
7. [data.yaml (Dataset Configuration)](#7-datayaml)

---

## 1. ModelTrain.py
This script manages model training using transfer learning from pre-trained YOLOv8 weights.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **1** | `import torch` | Imports the PyTorch library, which serves as the core deep learning backend. |
| **5** | `_original_load = torch.load` | Saves PyTorch's default `torch.load` function into a private reference so we can safely patch it. |
| **7-10** | `def safe_load(*args, **kwargs): ...` | Intercepts PyTorch model loading. In PyTorch 2.6+, an automatic security flag `weights_only=True` causes errors when unpickling custom YOLO models. This ensures `weights_only=False` is set by default. |
| **12** | `torch.load = safe_load` | Replaces the global `torch.load` with our patched `safe_load` function. |
| **14** | `from ultralytics import YOLO` | Imports the high-level YOLO API from Ultralytics to manage models, training, and prediction. |
| **16** | `if __name__ == '__main__':` | Standard Python boilerplate to ensure the code only runs if executed directly (mandatory on Windows multiprocessing). |
| **20** | `model = YOLO("yolov8m.pt")` | Loads the **YOLOv8 Medium** model with pre-trained weights from the COCO dataset (Transfer Learning). |
| **27** | `results = model.train(` | Calls the training function to start the forward/backward optimization loop. |
| **28** | `data="data.yaml",` | Points to the dataset configuration file that defines class labels and data paths. |
| **29** | `epochs=150,` | Total passes over the training dataset. 150 epochs provides ample time for weight convergence. |
| **30** | `imgsz=640,` | Sets the square image resolution ($640 \times 640$) fed into the convolutional neural network. |
| **31** | `batch=16,` | Passes 16 images per gradient update step to fit into system memory. |
| **32** | `patience=50,` | **Early stopping regularization:** If validation loss doesn't improve for 50 epochs, training stops to prevent overfitting. |
| **33** | `name='yolov8m_snake_custom',` | Specifies the folder name where training weights, graphs, and logs will be saved. |
| **34** | `device='cpu',` | Forces training on the CPU if no CUDA GPU is detected. |
| **35** | `verbose=True` | Prints loss values, precision, recall, and mAP after each epoch. |
| **38** | `print("Training Complete!...")` | Prints confirmation of output weights (`best.pt`). |

---

## 2. detection.py
This is the standalone detection script that processes a video stream, draws bounding boxes, identifies snake types, and saves snapshots.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **1-3** | `import os, datetime, cv2` | Imports OS utilities, timestamp generation, and OpenCV for video/image processing. |
| **5-15** | `try: ... torch.load = safe_load ...` | Patches PyTorch 2.6+ to allow loading custom YOLO weight files. |
| **17** | `from ultralytics import YOLO` | Imports the YOLO model interface. |
| **20** | `os.makedirs('DetectedSnakes', exist_ok=True)` | Ensures the directory `DetectedSnakes/` exists to store captured detection images. |
| **23-25** | `VIDEOS_DIR = ... video_path = ...` | Sets the path to test video `Snake 7.mp4` located in `videos/`. |
| **26-31** | `if os.path.exists(video_path): ... else: source = 0` | If the MP4 video exists, use it as the source; otherwise, fall back to webcam `0`. |
| **33** | `cap = cv2.VideoCapture(source)` | Initializes OpenCV's video capture object for the video file or webcam. |
| **34-36** | `if not cap.isOpened(): exit(1)` | Verifies if the camera/video stream opened successfully; exits on failure. |
| **38-42** | `ret, frame = cap.read() ...` | Reads the first frame to verify stream integrity and dimensions. |
| **44** | `H, W, _ = frame.shape` | Extracts the native height ($H$) and width ($W$) of the video frame. |
| **45** | `fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30` | Gets the frame rate of the video; defaults to 30 FPS. |
| **46-48** | `out = cv2.VideoWriter(...)` | Creates an MP4 video writer to record annotated output at `output_detection.mp4`. |
| **51-55** | `model_path = ... if not os.path.exists...` | Checks for fine-tuned weights (`runs/.../best.pt`); falls back to base `yolov8n.pt` if missing. |
| **58** | `model = YOLO(model_path)` | Instantiates the YOLO model by loading the neural network weights into memory. |
| **60** | `threshold = 0.5` | Sets the minimum confidence cutoff (50%) to discard weak false alarms. |
| **62** | `class_name_dict = {0: 'Non-Venomous Snake', 1: 'Venomous Snake'}` | Maps model class IDs to human-readable names. |
| **65** | `while ret:` | Main video loop: processes incoming frames continuously until the video ends or user stops it. |
| **66** | `results = model(frame, verbose=False)[0]` | **Deep Learning Inference:** Passes the frame through the YOLO neural network to get predictions. |
| **68-69** | `for result in results.boxes.data.tolist():` | Iterates through each detected object box. |
| **69** | `x1, y1, x2, y2, score, class_id = result` | Unpacks corner coordinates, confidence score, and predicted class ID. |
| **71** | `if score > threshold:` | Filters out any detection with confidence lower than 0.50. |
| **72-73** | `label = class_name_dict.get(...)` | Looks up the class name ('Non-Venomous Snake' or 'Venomous Snake'). |
| **75** | `box_color = (0, 0, 255) if cid == 1 else (0, 255, 0)` | Assigns **Red** `(0, 0, 255)` for Venomous and **Green** `(0, 255, 0)` for Non-Venomous. |
| **77** | `cv2.rectangle(frame, (int(x1), int(y1)), ...)` | Draws the bounding box around the detected snake on the frame. |
| **78-79** | `cv2.putText(frame, f"{label.upper()} {score:.2f}", ...)` | Renders text label and confidence percentage above the bounding box. |
| **81-83** | `cv2.imwrite(img_path, frame)` | Saves a timestamped snapshot of the detected snake into `DetectedSnakes/`. |
| **85** | `cv2.imshow("Snake Detection Live Feed", frame)` | Displays the live annotated video window on screen. |
| **86** | `out.write(frame)` | Writes the annotated frame into the output video file. |
| **88-89** | `if cv2.waitKey(1) & 0xFF == ord('q'): break` | Checks if the user pressed the 'q' key on keyboard; terminates loop if pressed. |
| **91** | `ret, frame = cap.read()` | Reads the next frame from the video source. |
| **93-95** | `cap.release(); out.release(); cv2.destroyAllWindows()` | Closes the video reader, saves the output file, and closes all display windows. |

---

## 3. validate_model.py
This script computes industry-standard deep learning accuracy metrics on your validation dataset.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **1-3** | `import os, sys, yaml` | Imports core Python system modules and PyYAML for parsing configuration files. |
| **5-14** | `import torch ... torch.load = safe_load` | Resolves PyTorch 2.6 security check for loading model checkpoints. |
| **16** | `from ultralytics import YOLO` | Imports YOLO model class. |
| **18** | `def validate():` | Defines the main validation routine. |
| **20-22** | `model_path = ...` | Resolves the location of trained weights (`best.pt` or `last.pt`). |
| **24-26** | `dataset_dir = os.path.join(base_dir, 'DataSets')` | Determines absolute path of the validation dataset. |
| **28-41** | `with open(temp_yaml, 'w') as f: yaml.dump(...)` | Writes a clean temporary `temp_val_data.yaml` with explicit absolute paths for validation. |
| **48-49** | `metrics = model.val(data=temp_yaml, verbose=True)` | **Deep Learning Validation:** Runs evaluation across all validation images. |
| **54** | `print(f"Precision: {metrics.box.mp:.4f}")` | **Precision:** $\frac{TP}{TP + FP}$ — proportion of detected snakes that are true snakes. |
| **55** | `print(f"Recall: {metrics.box.mr:.4f}")` | **Recall:** $\frac{TP}{TP + FN}$ — proportion of actual snakes successfully detected. |
| **56** | `print(f"mAP@50: {metrics.box.map50:.4f}")` | **Mean Average Precision at IoU=0.50:** Core object detection benchmark. |
| **57** | `print(f"mAP@50-95: {metrics.box.map:.4f}")` | **COCO mAP (0.50:0.95):** Stricter metric averaging mAP across IoU thresholds from 50% to 95%. |
| **63-67** | `finally: os.remove(temp_yaml)` | Cleans up the temporary YAML configuration file. |

---

## 4. Alert_System.py
Integrates webcam detection with Selenium browser automation to send WhatsApp messages with photos.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **1-3** | `import os, time, cv2` | Imports file system, time-tracking, and OpenCV modules. |
| **5-17** | `import torch ... from ultralytics import YOLO` | Safely imports YOLO with weights patching. |
| **20-27** | `model = YOLO(model_path)` | Loads detection weights into memory. |
| **31** | `whatsapp_contact_name = 'Varun'` | Target contact or group name to receive WhatsApp alerts. |
| **32** | `chromedriver_path = ...` | Path to `chromedriver.exe` for controlling Google Chrome via Selenium. |
| **35** | `cap = cv2.VideoCapture(0)` | Opens webcam index `0` for live real-time monitoring. |
| **40-41** | `ALERT_COOLDOWN = 60` | Cooldown timer (60s) to avoid spamming multiple alerts for the same snake. |
| **44-77** | `def send_whatsapp_alert(image_path):` | Uses Selenium WebDriver to: 1) Open WhatsApp Web, 2) Search contact name, 3) Click attachment icon, 4) Upload `snake_detected.jpg`, 5) Click send. |
| **80-85** | `while cap.isOpened(): ret, frame = cap.read()` | Continuously captures camera frames. |
| **86** | `results = model(frame, verbose=False)[0]` | Runs YOLO deep inference on the camera frame. |
| **88-93** | `for result in results.boxes.data.tolist():` | Loops through detected objects; checks if confidence $> 0.5$ and class is a snake. |
| **94-96** | `cv2.rectangle(...); cv2.putText(...)` | Draws a red warning box and writes `'SNAKE DETECTED!!!'`. |
| **98-99** | `if now - last_alert_time > ALERT_COOLDOWN:` | Checks if 60 seconds have passed since the previous alert. |
| **101** | `cv2.imwrite(image_name, frame)` | Saves the captured evidence photo. |
| **104-105** | `threading.Thread(target=send_whatsapp_alert, ...).start()` | **Non-blocking threading:** Launches WhatsApp alert in the background so video capture doesn't freeze. |
| **108-111** | `cv2.imshow(...); if cv2.waitKey(1) == ord('q'): break` | Displays live camera feed; quits when 'q' is pressed. |

---

## 5. AlertSystem.py
Alternative alert pipeline that runs on recorded videos and uses the `pywhatkit` library.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **19-22** | `os.makedirs(VIDEOS_DIR, exist_ok=True) ...` | Prepares `videos/` and `ImageDetected/` folders. |
| **25-32** | `video_path = os.path.join(VIDEOS_DIR, 'Snake 6.mp4')` | Loads sample test video `Snake 6.mp4`. |
| **40** | `model = YOLO(model_path)` | Initializes the YOLOv8 model. |
| **57** | `out = cv2.VideoWriter(...)` | Records processed output to `Snake_6_out.mp4`. |
| **60** | `target_phone = os.getenv('TARGET_PHONE', '+91XXXXXXXXXX')` | Target phone number for WhatsApp message. |
| **64** | `results = model(frame, verbose=False)[0]` | Deep learning inference pass on video frame. |
| **81-84** | `if frame_count % 220 == 0 ... pwt.sendwhats_image(...)` | Sends a WhatsApp alert with the detected photo every 220 frames via PyWhatKit. |
| **88-89** | `cv2.imshow(...); out.write(frame)` | Shows frame and appends it to output video file. |

---

## 6. get_chat_id.py
Helper tool to connect your project with Telegram Bot API.

| Line # | Code | Technical Explanation |
| :--- | :--- | :--- |
| **1-2** | `import requests, time` | Imports HTTP request library and time delay utilities. |
| **4** | `TOKEN = "8578560462:AAH4ZPIM02L7UBxc6QY3PjBNzaKu-kKYlUo"` | Telegram Bot Token generated from BotFather. |
| **5** | `URL = f"https://api.telegram.org/bot{TOKEN}/getUpdates"` | Telegram Bot API endpoint to fetch recent messages. |
| **12-14** | `while True: response = requests.get(URL, ...).json()` | Polls Telegram servers for user interactions. |
| **16-29** | `chat_id = chat_obj.get("id")` | Extracts the user's unique numeric Chat ID from incoming message JSON. |
| **31-36** | `print(f"YOUR CHAT ID: {chat_id}")` | Displays your Chat ID to paste into the Streamlit dashboard settings. |

---

## 7. data.yaml
Dataset configuration specifying split paths and class labels.

```yaml
train: ./Dataset/train/images   # Line 1: Relative path to training images
val: ./Dataset/valid/images     # Line 2: Relative path to validation images
test: ./Dataset/test/images     # Line 3: Relative path to test images

nc: 2                           # Line 5: Number of classes (2)
names: ['Non-Venomous Snake', 'Venomous Snake'] # Line 6: Class label strings
```
