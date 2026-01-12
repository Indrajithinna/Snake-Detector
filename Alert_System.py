import os
from ultralytics import YOLO
import cv2
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time

# --- Model setup ---
model_path = os.path.join('.', 'DataSets', 'runs', 'detect', 'train', 'weights', 'last.pt')
model = YOLO(model_path)
threshold = 0.5

# --- WhatsApp setup ---
whatsapp_contact_name = 'Varun'  # Replace with the contact to alert
chromedriver_path = os.path.join(os.getcwd(), "chromedriver.exe")  # Path to your Chrome WebDriver

# --- Video capture ---
cap = cv2.VideoCapture(0)

# --- WhatsApp Alert Function ---
def send_whatsapp_alert(image_path):
    driver = webdriver.Chrome(chromedriver_path)
    driver.get("https://web.whatsapp.com/")

    # Wait for WhatsApp Web to load (adjust time if needed)
    wait = WebDriverWait(driver, 20)
    search_box = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="side"]/div[1]/div/label/div/div[2]')))
    search_box.send_keys(whatsapp_contact_name + '\n')

    # Find and click the attachment button
    attachment_button = wait.until(EC.presence_of_element_located((By.XPATH,
                                                                   '//*[@id="main"]/footer/div[1]/div[1]/div[2]/div/div')))
    attachment_button.click()

    # Find and click the image attachment option
    image_button = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="main"]/footer/div[1]/div[1]/div[2]/div/span/div/div/ul/li[1]/button')))
    image_button.click()

    # Select image and send
    input_field = wait.until(EC.presence_of_element_located((By.XPATH, '//input[@accept="image/*,video/mp4,video/3gpp,video/quicktime"]')))
    input_field.send_keys(image_path)
    time.sleep(2)  # Small delay to allow image upload
    send_button = wait.until(EC.presence_of_element_located((By.XPATH, '//*[@id="app"]/div/div/div[2]/div[2]/span/div/span/div/div/div[2]/span/div/div')))
    send_button.click()

    driver.quit()

# --- Main Detection Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result

        if score > threshold and results.names[int(class_id)].lower() == 'snake':
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
            cv2.putText(frame, 'SNAKE DETECTED!!!', (int(x1), int(y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)

            # Save image
            image_name = 'snake_detected.jpg'
            cv2.imwrite(image_name, frame)

            # Send WhatsApp alert
            send_whatsapp_alert(image_name)

    cv2.imshow("Real-time Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
