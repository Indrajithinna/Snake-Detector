import os
import cv2
from datetime import datetime

# Fix for PyTorch 2.6+ security restriction with custom YOLO models
try:
    import torch
    _original_load = torch.load
    def safe_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = safe_load
except Exception:
    pass

from ultralytics import YOLO

VIDEOS_DIR = os.path.join('.', 'videos')
IMAGE_DIR = os.path.join('.', 'ImageDetected')
os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

# Select video source (fallback to webcam 0 if video does not exist)
video_path = os.path.join(VIDEOS_DIR, 'Snake 6.mp4')
if os.path.exists(video_path):
    source = video_path
    print(f"Loading video: {video_path}")
else:
    print(f"Notice: Video '{video_path}' not found. Falling back to webcam (source 0).")
    source = 0

model_path = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'last.pt')
if not os.path.exists(model_path):
    model_path = os.path.join('.', 'DataSets', 'runs', 'detect', 'train', 'weights', 'last.pt')
if not os.path.exists(model_path):
    model_path = 'yolov8n.pt'

print(f"Loading model: {model_path}")
model = YOLO(model_path)
threshold = 0.5

cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"Error: Could not open video source {source}.")
    exit(1)

ret, frame = cap.read()
if not ret or frame is None:
    print("Error: Could not read frame from source.")
    cap.release()
    exit(1)

H, W, _ = frame.shape
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
video_path_out = os.path.join(VIDEOS_DIR, 'Snake_6_out.mp4')
out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

frame_count = 0
target_phone = os.getenv('TARGET_PHONE', '+91XXXXXXXXXX')

print("Starting AlertSystem loop. Press 'q' to quit.")
while ret:
    results = model(frame, verbose=False)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result
        label = results.names.get(int(class_id), 'Snake')

        if score > threshold and ('snake' in label.lower() or label in ['0', '1']):
            # Red box for detected snake
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
            cv2.putText(frame, f"{label.upper()} {score:.2f}", (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)

            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            img_path = os.path.join(IMAGE_DIR, f'detection_{timestamp}.jpg')
            cv2.imwrite(img_path, frame)

            # Send WhatsApp alert via PyWhatKit every 220 frames if valid phone provided
            if frame_count % 220 == 0 and 'X' not in target_phone:
                try:
                    import pywhatkit as pwt
                    pwt.sendwhats_image(target_phone, img_path, f"Snake Detected {timestamp}", 15, False, 3)
                except Exception as e:
                    print(f"PyWhatKit alert error: {e}")

    cv2.imshow("Live Stream", frame)
    out.write(frame)

    frame_count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    ret, frame = cap.read()

cap.release()
out.release()
cv2.destroyAllWindows()