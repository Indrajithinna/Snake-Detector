import os
import time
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

# --- Model setup (prioritizing best.pt for maximum accuracy) ---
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

# --- WhatsApp setup ---
whatsapp_contact_name = 'Varun'  # Replace with the contact to alert
chromedriver_path = os.path.join(os.getcwd(), "chromedriver.exe")

# --- Video capture ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Warning: Could not open default webcam (index 0).")

# Throttle WhatsApp alerts (max once every 60 seconds)
last_alert_time = 0
ALERT_COOLDOWN = 60

# --- WhatsApp Alert Function ---
def send_whatsapp_alert(image_path):
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.wait import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC

        service = Service(chromedriver_path) if os.path.exists(chromedriver_path) else None
        driver = webdriver.Chrome(service=service) if service else webdriver.Chrome()
        driver.get("https://web.whatsapp.com/")

        wait = WebDriverWait(driver, 20)
        search_box = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="side"]/div[1]/div/label/div/div[2]')))
        search_box.send_keys(whatsapp_contact_name + '\n')

        attachment_button = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="main"]/footer/div[1]/div[1]/div[2]/div/div')))
        attachment_button.click()

        image_button = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="main"]/footer/div[1]/div[1]/div[2]/div/span/div/div/ul/li[1]/button')))
        image_button.click()

        input_field = wait.until(EC.presence_of_element_located((By.XPATH, '//input[@accept="image/*,video/mp4,video/3gpp,video/quicktime"]')))
        input_field.send_keys(os.path.abspath(image_path))
        time.sleep(2)

        send_button = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="app"]/div/div/div[2]/div[2]/span/div/span/div/div/div[2]/span/div/div')))
        send_button.click()
        time.sleep(2)
        driver.quit()
        print("WhatsApp alert sent successfully.")
    except Exception as e:
        print(f"WhatsApp alert error: {e}")

# --- Main Detection Loop ---
print("Running Alert_System. Press 'q' to quit.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("End of stream or unable to read frame.")
        break

    results = model(frame, verbose=False)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result
        label = results.names.get(int(class_id), '').lower()

        # Check for 'snake' in class name (matches both 'non-venomous snake' and 'venomous snake')
        if score > threshold and ('snake' in label or label == '0' or label == '1'):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
            cv2.putText(frame, 'SNAKE DETECTED!!!', (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)

            now = time.time()
            if now - last_alert_time > ALERT_COOLDOWN:
                image_name = 'snake_detected.jpg'
                cv2.imwrite(image_name, frame)
                print(f"[{time.strftime('%X')}] Snake detected! Triggering alert...")
                # Run alert in a non-blocking background thread or process
                import threading
                threading.Thread(target=send_whatsapp_alert, args=(image_name,), daemon=True).start()
                last_alert_time = now

    cv2.imshow("Real-time Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
