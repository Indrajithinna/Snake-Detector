import os
import datetime
import cv2
from ultralytics import YOLO

VIDEOS_DIR = os.path.join('.', 'images')

video_path = os.path.join(VIDEOS_DIR, 'Snake 7.mp4')
video_path_out = '{}_out.mp4'.format(video_path)

cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
H, W, _ = frame.shape
out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'MP4V'), int(cap.get(cv2.CAP_PROP_FPS)), (W, H))

model_path = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'last.pt')

# Load a model
model = YOLO(model_path)  # load a custom model

threshold = 0.5

class_name_dict = {0: 'Venomous Snake', 1: 'Non Venomous Snake'}

cnt = 1
while ret:
    cv2.imshow("live stream", frame)
    cv2.waitKey(1)
    results = model(frame)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result

        if score > threshold:
            cv2.rectangle(frame, (int(x1), int(y1), int(x2), int(y2)), (0, 255, 0), 4)
            cv2.putText(frame, class_name_dict[int(class_id)].upper(), (int(x1), int(y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

            year = datetime.datetime.now().strftime("%Y")
            month = datetime.datetime.now().strftime("%m")
            day = datetime.datetime.now().strftime("%d")
            time = datetime.datetime.now().strftime("%H:%M:%S")
            name = day + "-" + month + "-" + year

            img_path = "DetectedSnakes//" + name + '.jpg'
            cv2.imwrite(img_path, frame)
            out.write(frame)

    ret, frame = cap.read()

cap.release()
out.release()
cv2.destroyAllWindows()

