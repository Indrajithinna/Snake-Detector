import os
import cv2
from ultralytics import YOLO
from datetime import datetime
import pywhatkit as pwt

VIDEOS_DIR = os.path.join('.', 'videos')
IMAGE_DIR = os.path.join('.', 'ImageDetected')  # Dedicated directory for storing images

video_path = os.path.join(VIDEOS_DIR, 'Snake 6.mp4')
video_path_out = '{}_out.mp4'.format(video_path)

model_path = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'last.pt')
model = YOLO(model_path)
threshold = 0.5

# Ensure the image directory exists
os.makedirs(IMAGE_DIR, exist_ok=True)


cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
H, W, _ = frame.shape
out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (W, H))

frame_count = 0  # Track processed frames

while ret:
    results = model(frame)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result
        if score > threshold:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
            cv2.putText(frame, results.names[int(class_id)].upper(), (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

            # Generate image filename with timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            img_path = os.path.join(IMAGE_DIR, f'detection_{timestamp}.jpg')
            cv2.imwrite(img_path, frame)

            # Send WhatsApp alert with more control over frequency
            if frame_count % 220 == 0:  # Send alert every 60 frames
                pwt.sendwhats_image('+91XXXXXXXXXX', img_path, f"Snake Detected {timestamp}", 15, False, 3)

    cv2.imshow("Live Stream", frame)
    out.write(frame)

    frame_count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    ret, frame = cap.read()

cap.release()
out.release()
cv2.destroyAllWindows()