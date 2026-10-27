import os
import datetime
import cv2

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

# Create detected snakes folder
os.makedirs('DetectedSnakes', exist_ok=True)

# Select video source (fallback to webcam 0 if video does not exist)
VIDEOS_DIR = os.path.join('.', 'videos')
video_path = os.path.join(VIDEOS_DIR, 'Snake 7.mp4')

if os.path.exists(video_path):
    source = video_path
    print(f"Loading video from: {video_path}")
else:
    print(f"Video '{video_path}' not found. Falling back to default webcam (index 0).")
    source = 0

cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f"Error: Could not open video source {source}.")
    exit(1)

ret, frame = cap.read()
if not ret or frame is None:
    print("Error: Could not read frame from video source.")
    cap.release()
    exit(1)

H, W, _ = frame.shape
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
video_path_out = os.path.join(VIDEOS_DIR, 'output_detection.mp4')
os.makedirs(VIDEOS_DIR, exist_ok=True)
out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

# Load model weights (prioritizing best.pt for maximum accuracy)
model_path = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'best.pt')
if not os.path.exists(model_path):
    model_path = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'last.pt')
if not os.path.exists(model_path):
    model_path = os.path.join('.', 'DataSets', 'runs', 'detect', 'train', 'weights', 'last.pt')
if not os.path.exists(model_path):
    model_path = 'yolov8n.pt'

print(f"Loading model: {model_path}")
model = YOLO(model_path)

threshold = 0.5
# 0 = Non-Venomous Snake, 1 = Venomous Snake (aligned with data.yaml)
class_name_dict = {0: 'Non-Venomous Snake', 1: 'Venomous Snake'}

print("Starting detection loop. Press 'q' to quit.")
while ret:
    results = model(frame, verbose=False)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result

        if score > threshold:
            cid = int(class_id)
            label = class_name_dict.get(cid, results.names.get(cid, 'Snake'))
            # Venomous -> Red, Non-Venomous -> Green
            box_color = (0, 0, 255) if cid == 1 else (0, 255, 0)

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 3)
            cv2.putText(frame, f"{label.upper()} {score:.2f}", (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2, cv2.LINE_AA)

            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            img_path = os.path.join("DetectedSnakes", f"detection_{timestamp}.jpg")
            cv2.imwrite(img_path, frame)

    cv2.imshow("Snake Detection Live Feed", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    ret, frame = cap.read()

cap.release()
out.release()
cv2.destroyAllWindows()
print("Detection finished.")
