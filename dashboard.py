import streamlit as st
import cv2
import os
import time
import threading
import requests
import pandas as pd
from ultralytics import YOLO
from datetime import datetime
import platform

# Audio backend handling (playsound with safe winsound fallback on Windows)
try:
    from playsound import playsound
    AUDIO_BACKEND = 'playsound'
except ImportError:
    try:
        import winsound
        AUDIO_BACKEND = 'winsound'
    except ImportError:
        AUDIO_BACKEND = 'none'

# --- Page Config ---
st.set_page_config(
    page_title="Snake Detector AI",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Styles ---
st.markdown("""
<style>
    .main-header {
        font-family: 'Helvetica Neue', sans-serif;
        color: #FAFAFA;
        text-align: center;
        font-weight: 300;
        font-size: 3rem;
        margin-bottom: 20px;
        text-shadow: 0 0 10px #00ff00;
    }
    .alert-box-venomous {
        padding: 20px;
        background-color: #dc3545;
        color: white;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        animation: blink 1s infinite;
        border: 2px solid #ff0000;
        margin-bottom: 10px;
    }
    .alert-box-nonvenomous {
        padding: 20px;
        background-color: #fd7e14;
        color: white;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        border: 2px solid #e8590c;
        margin-bottom: 10px;
    }
    @keyframes blink {
        50% { opacity: 0.5; }
    }
    .safe-box {
        padding: 20px;
        background-color: #28a745;
        color: white;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        margin-bottom: 10px;
    }
    .stat-card {
        background-color: #262730;
        padding: 15px;
        border-radius: 5px;
        text-align: center;
        border: 1px solid #4e4e4e;
    }
</style>
""", unsafe_allow_html=True)

# --- Constants & Setup ---
ALARM_FILE = os.path.join(os.getcwd(), 'alarm.mp3')
SAVE_DIR = os.path.join(os.getcwd(), 'DetectedSnakes')
os.makedirs(SAVE_DIR, exist_ok=True)

# --- State Management ---
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'last_telegram_time' not in st.session_state:
    st.session_state.last_telegram_time = 0

# --- Helper Functions ---
def load_model(path):
    try:
        # Fix for PyTorch 2.6+ security restriction
        import torch
        _original_load = torch.load
        
        def safe_load(*args, **kwargs):
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False 
            return _original_load(*args, **kwargs)
            
        torch.load = safe_load
        model = YOLO(path)
        torch.load = _original_load
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def play_alarm():
    """Play alarm sound safely in a thread."""
    try:
        if AUDIO_BACKEND == 'playsound' and os.path.exists(ALARM_FILE):
            try:
                playsound(ALARM_FILE)
                return
            except Exception:
                pass
        # Fallback to Windows native winsound
        try:
            import winsound
            winsound.Beep(1200, 800)
        except Exception:
            pass
    except Exception as e:
        print(f"Audio alert error: {e}")

def send_telegram(token, chat_id, image_path, caption="⚠️ Snake Detected!"):
    """Send image to Telegram."""
    if not token or not chat_id:
        return
    
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    try:
        with open(image_path, "rb") as img:
            payload = {"chat_id": chat_id, "caption": caption}
            files = {"photo": img}
            requests.post(url, data=payload, files=files, timeout=8)
    except Exception as e:
        print(f"Telegram error: {e}")

def get_analytics_data():
    """Parse filenames in DetectedSnakes to create a DataFrame."""
    data = []
    if not os.path.exists(SAVE_DIR):
        return pd.DataFrame()
    
    for filename in os.listdir(SAVE_DIR):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        filepath = os.path.join(SAVE_DIR, filename)
        if not os.path.isfile(filepath):
            continue
            
        dt = None
        # Try formats: snake_YYYY-MM-DD_HH-MM-SS.jpg or detection_YYYY-MM-DD_HH-MM-SS.jpg
        for prefix in ["snake_", "detection_"]:
            if filename.startswith(prefix):
                time_str = filename.replace(prefix, "").rsplit(".", 1)[0]
                try:
                    dt = datetime.strptime(time_str, "%Y-%m-%d_%H-%M-%S")
                    break
                except ValueError:
                    pass
        
        # Fallback to DD-MM-YYYY format (e.g. 31-03-2024.jpg)
        if not dt:
            base_name = filename.rsplit(".", 1)[0]
            try:
                dt = datetime.strptime(base_name, "%d-%m-%Y")
            except ValueError:
                try:
                    dt = datetime.fromtimestamp(os.path.getmtime(filepath))
                except Exception:
                    continue

        if dt:
            data.append({"Datetime": dt, "Hour": dt.hour, "Date": dt.date()})
    
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)

# --- Main App ---
st.markdown('<h1 class="main-header">🐍 Snake Detector AI</h1>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["🔴 Live Monitor", "📊 Analytics", "⚙️ Settings"])

# --- Sidebar Defaults (Prioritize best.pt) ---
default_model = os.path.join('.', 'runs', 'detect', 'train', 'weights', 'best.pt')
if not os.path.exists(default_model):
    default_model = os.path.join('.', 'DataSets', 'runs', 'detect', 'train', 'weights', 'last.pt')
if not os.path.exists(default_model):
    default_model = "yolov8n.pt"

# --- TAB 1: Live Monitor ---
with tab1:
    col_ctrl, col_feed = st.columns([1, 3])
    
    with col_ctrl:
        st.subheader("Controls")
        
        model_path = default_model
        st.caption(f"Weights: `{os.path.basename(model_path)}`")
        conf_threshold = st.slider("Confidence", 0.0, 1.0, 0.45, 0.05)
        
        st.markdown("---")
        input_source = st.radio("Input Source", ("Webcam", "IP Webcam", "Video File"))
        video_file = None
        ip_url = None
        
        if input_source == "Video File":
            uploaded_file = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov'])
            if uploaded_file is not None:
                temp_file = os.path.join("videos", "temp_upload.mp4")
                os.makedirs("videos", exist_ok=True)
                with open(temp_file, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                video_file = temp_file
                st.success("Video loaded!")
            else:
                st.info("Please upload a video file.")
        
        elif input_source == "IP Webcam":
            ip_url = st.text_input("IP URL", value="http://192.168.1.5:8080/video", help="Enter the URL from IP Webcam app")
            
        st.markdown("---")
        start_btn = st.button("START DETECTION", type="primary", use_container_width=True)
        stop_btn = st.button("STOP", use_container_width=True)
        
        if start_btn: st.session_state.is_running = True
        if stop_btn: st.session_state.is_running = False

    with col_feed:
        video_placeholder = st.empty()
        status_placeholder = st.empty()

    # --- Detection Logic ---
    if st.session_state.is_running:
        model = load_model(model_path)
        if model:
            if input_source == "Video File" and not video_file:
                st.warning("Please upload a video first!")
                st.session_state.is_running = False
            elif input_source == "IP Webcam" and not ip_url:
                st.warning("Please enter a valid IP URL!")
                st.session_state.is_running = False
            else:
                if input_source == "Webcam":
                    source = 0
                elif input_source == "IP Webcam":
                    source = ip_url
                else:
                    source = video_file
                    
                cap = cv2.VideoCapture(source)
            
            if not cap.isOpened():
                st.error("Cannot open video source.")
                st.session_state.is_running = False
            else:
                last_alert_time = 0
                
                while st.session_state.is_running and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        st.info("Video stream ended.")
                        st.session_state.is_running = False
                        break
                    
                    # Inference
                    results = model(frame, verbose=False)[0]
                    venomous_detected = False
                    non_venomous_detected = False
                    
                    for box in results.boxes.data.tolist():
                        x1, y1, x2, y2, score, cls_id = box
                        cid = int(cls_id)
                        label = results.names.get(cid, str(cid))
                        
                        if score > conf_threshold:
                            is_venomous = 'venomous' in label.lower() and 'non' not in label.lower()
                            is_non_venomous = 'non' in label.lower() or ('snake' in label.lower() and not is_venomous)
                            
                            if is_venomous:
                                venomous_detected = True
                                box_color = (0, 0, 255)  # Red
                            else:
                                non_venomous_detected = True
                                box_color = (0, 255, 0)  # Green
                            
                            # Draw bounding box & label
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 3)
                            cv2.putText(frame, f"{label.upper()} {score:.2f}", (int(x1), int(y1)-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)
                    
                    # Actions & Alerts
                    now = time.time()
                    if venomous_detected or non_venomous_detected:
                        if venomous_detected:
                            status_placeholder.markdown('<div class="alert-box-venomous">🚨 VENOMOUS SNAKE DETECTED!</div>', unsafe_allow_html=True)
                            alert_caption = "🚨 CRITICAL ALERT: Venomous Snake Detected!"
                        else:
                            status_placeholder.markdown('<div class="alert-box-nonvenomous">⚠️ NON-VENOMOUS SNAKE DETECTED</div>', unsafe_allow_html=True)
                            alert_caption = "⚠️ Alert: Non-Venomous Snake Detected"
                        
                        # Timestamped Image
                        timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                        img_path = os.path.join(SAVE_DIR, f"snake_{timestamp_str}.jpg")
                        
                        # 1. Save Image (Max 1 per second)
                        if now - last_alert_time > 1.0:
                             cv2.imwrite(img_path, frame)
                        
                        # 2. Audio Alarm (Max 1 per 3 seconds)
                        if st.session_state.get('enable_audio', True) and (now - last_alert_time > 3.0):
                            threading.Thread(target=play_alarm, daemon=True).start()
                            last_alert_time = now

                        # 3. Telegram Alert (Max 1 per 60 seconds)
                        tg_token = st.session_state.get('tg_token', '')
                        tg_chat = st.session_state.get('tg_chat', '')
                        if tg_token and tg_chat and (now - st.session_state.last_telegram_time > 60.0):
                            if not os.path.exists(img_path):
                                cv2.imwrite(img_path, frame)
                            threading.Thread(target=send_telegram, args=(tg_token, tg_chat, img_path, alert_caption)).start()
                            st.session_state.last_telegram_time = now
                            st.toast("📨 Telegram Alert Sent!")
                            
                    else:
                        status_placeholder.markdown('<div class="safe-box">✅ MONITORING AREA - ALL CLEAR</div>', unsafe_allow_html=True)

                    # Update Stream
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame, channels="RGB", use_container_width=True)
                
                cap.release()

# --- TAB 2: Analytics ---
with tab2:
    st.subheader("📈 Detection History")
    if st.button("Refresh Data"):
        st.rerun()
        
    df = get_analytics_data()
    
    if not df.empty:
        col_metrics1, col_metrics2 = st.columns(2)
        with col_metrics1:
            st.metric("Total Detections", len(df))
        with col_metrics2:
            last_seen = df['Datetime'].max().strftime("%Y-%m-%d %H:%M:%S")
            st.metric("Last Seen", last_seen)
            
        st.markdown("### Activity by Hour")
        hourly_counts = df['Hour'].value_counts().reindex(range(24), fill_value=0).sort_index()
        st.bar_chart(hourly_counts)
        
        st.markdown("### Recent Snapshots")
        images = sorted(
            [os.path.join(SAVE_DIR, f) for f in os.listdir(SAVE_DIR)
             if os.path.isfile(os.path.join(SAVE_DIR, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))],
            key=os.path.getmtime, reverse=True
        )[:8]
        
        cols = st.columns(4)
        for idx, img in enumerate(images):
            with cols[idx % 4]:
                st.image(img, caption=os.path.basename(img), use_container_width=True)
    else:
        st.info("No detection data found yet. Start the monitor to collect data.")

# --- TAB 3: Settings ---
with tab3:
    st.subheader("🔔 Notification Settings")
    st.write("Configure Telegram to receive alerts on your phone.")
    
    st.session_state.enable_audio = st.checkbox("Enable Audio Alarm", value=True)
    
    st.markdown("#### Telegram Setup")
    default_token = '8578560462:AAH4ZPIM02L7UBxc6QY3PjBNzaKu-kKYlUo'
    default_chat_id = '2119417608'
    
    st.session_state.tg_token = st.text_input("Bot Token", value=st.session_state.get('tg_token', default_token), type="password", help="Get this from @BotFather")
    st.session_state.tg_chat = st.text_input("Chat ID", value=st.session_state.get('tg_chat', default_chat_id), help="Get this from @userinfobot or type your channel name")
    
    if st.button("Test Telegram Alert"):
        if st.session_state.tg_token and st.session_state.tg_chat:
            st.info("Sending test message...")
            try:
                url = f"https://api.telegram.org/bot{st.session_state.tg_token}/sendMessage"
                payload = {"chat_id": st.session_state.tg_chat, "text": "🐍 Snake Detector: This is a test alert!"}
                resp = requests.post(url, json=payload, timeout=8)
                if resp.status_code == 200:
                    st.success("Test successful! You should receive a message.")
                else:
                    st.error(f"Failed: {resp.text}")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.warning("Please enter both Token and Chat ID.")
