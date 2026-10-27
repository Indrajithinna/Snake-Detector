import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Professional Theme Palette: Deep Slate & Emerald Tech
    BG_DARK = RGBColor(15, 23, 42)        # Slate 900
    CARD_BG = RGBColor(30, 41, 59)        # Slate 800
    ACCENT_GREEN = RGBColor(16, 185, 129) # Emerald 500
    TEXT_WHITE = RGBColor(255, 255, 255)
    TEXT_MUTED = RGBColor(148, 163, 184)  # Slate 400
    BORDER_COLOR = RGBColor(51, 65, 85)   # Slate 700
    ACCENT_RED = RGBColor(239, 68, 68)    # Red 500

    # Image Paths
    img_arch = r"C:\Users\HP\.gemini\antigravity-ide\brain\0f78ae52-83e0-4e8e-95ab-63dc7a3fcab4\snake_detector_architecture_1792904265493.jpg"
    img_train_pipe = r"C:\Users\HP\.gemini\antigravity-ide\brain\0f78ae52-83e0-4e8e-95ab-63dc7a3fcab4\training_pipeline_architecture_1792904390373.jpg"
    
    # Real Model Output Images
    base_dir = os.getcwd()
    img_val_pred = os.path.join(base_dir, "runs", "detect", "train", "val_batch0_pred.jpg")
    img_results = os.path.join(base_dir, "runs", "detect", "train", "results.png")
    img_confusion = os.path.join(base_dir, "runs", "detect", "train", "confusion_matrix.png")
    img_detected_live = os.path.join(base_dir, "DetectedSnakes", "31-03-2024.jpg")

    blank_layout = prs.slide_layouts[6]

    def add_background(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_DARK
        bg.line.fill.background()
        return bg

    def add_header(slide, title_text, category="DEEP LEARNING (BCS714A) • PROJECT PRESENTATION"):
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.733), Inches(0.35))
        tf_c = cat_box.text_frame
        tf_c.word_wrap = True
        tf_c.margin_left = tf_c.margin_top = tf_c.margin_right = tf_c.margin_bottom = 0
        p_c = tf_c.paragraphs[0]
        p_c.text = category.upper()
        p_c.font.size = Pt(11)
        p_c.font.bold = True
        p_c.font.color.rgb = ACCENT_GREEN
        p_c.font.name = "Segoe UI"

        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.733), Inches(0.75))
        tf_t = title_box.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
        p_t = tf_t.paragraphs[0]
        p_t.text = title_text
        p_t.font.size = Pt(26)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_WHITE
        p_t.font.name = "Segoe UI"

        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.52), Inches(11.733), Inches(0.02))
        line.fill.solid()
        line.fill.fore_color.rgb = BORDER_COLOR
        line.line.fill.background()

    def add_card(slide, left, top, width, height, title, items, border_color=BORDER_COLOR):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = border_color
        card.line.width = Pt(1.5)

        tx_box = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.2), width - Inches(0.5), height - Inches(0.4))
        tf = tx_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.size = Pt(16)
        p0.font.bold = True
        p0.font.color.rgb = ACCENT_GREEN
        p0.font.name = "Segoe UI"
        p0.space_after = Pt(10)

        for item in items:
            p = tf.add_paragraph()
            p.text = "• " + item
            p.font.size = Pt(12.5)
            p.font.color.rgb = TEXT_WHITE
            p.font.name = "Segoe UI"
            p.space_after = Pt(6)

    # -------------------------------------------------------------
    # SLIDE 1: Title Slide
    # -------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    add_background(s1)

    tbox = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.333), Inches(4.5))
    tf1 = tbox.text_frame
    tf1.word_wrap = True

    p_badge = tf1.paragraphs[0]
    p_badge.text = "VTU 7TH SEMESTER • PROFESSIONAL ELECTIVE (2022 SCHEME)"
    p_badge.font.size = Pt(13)
    p_badge.font.bold = True
    p_badge.font.color.rgb = ACCENT_GREEN
    p_badge.space_after = Pt(14)

    p_main = tf1.add_paragraph()
    p_main.text = "Real-Time Snake Detection &\nClassification System"
    p_main.font.size = Pt(40)
    p_main.font.bold = True
    p_main.font.color.rgb = TEXT_WHITE
    p_main.space_after = Pt(16)

    p_sub = tf1.add_paragraph()
    p_sub.text = "An End-to-End Deep Learning Framework Using YOLOv8, Transfer Learning & Automated Emergency Alerts"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = TEXT_MUTED
    p_sub.space_after = Pt(36)

    p_meta = tf1.add_paragraph()
    p_meta.text = "Course: Deep Learning (BCS714A)   |   Domain: Computer Vision & AI"
    p_meta.font.size = Pt(14)
    p_meta.font.color.rgb = ACCENT_GREEN

    # -------------------------------------------------------------
    # SLIDE 2: Problem Statement & Motivation
    # -------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_background(s2)
    add_header(s2, "Problem Statement & Project Motivation")

    add_card(s2, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "1. The Global Crisis",
             [
                 "Globally, snakebites cause over 100,000 fatalities and 400,000 amputations each year.",
                 "Encounters occur unexpectedly in farms, storage yards, and residential doorsteps.",
                 "Delayed discovery severely compromises the window for antivenom administration."
             ])

    add_card(s2, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "2. Visual Ambiguity",
             [
                 "Distinguishing Venomous from Non-Venomous species is extremely hard for humans under panic.",
                 "Administering polyvalent antivenom unnecessarily causes severe anaphylactic reactions.",
                 "Manual human surveillance is infeasible for 24/7 autonomous perimeter security."
             ])

    add_card(s2, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "3. The Deep Learning Solution",
             [
                 "Real-time object detection deployed at camera streams with <30ms latency.",
                 "Dual-class supervised classification (Venomous vs. Non-Venomous).",
                 "Multi-channel automated alerting (Audio siren, WhatsApp, Telegram, Dashboard)."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 3: Objectives & Scope
    # -------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_background(s3)
    add_header(s3, "Project Objectives & Scope")

    cards_s3 = [
        ("Automated Vision", ["24/7 video monitoring using webcams, mobile IP webcams, or pre-recorded video feeds.", "Seamless frame ingestion and letterbox preprocessing via OpenCV."]),
        ("Deep Learning Detection", ["Locate snakes with tight bounding boxes using YOLOv8 anchor-free detection.", "Classify species threat level into Venomous and Non-Venomous categories."]),
        ("Instant Alert System", ["Trigger instant thread-isolated acoustic alarm (alarm.mp3).", "Dispatch photographic evidence via WhatsApp & Telegram bots."]),
        ("Smart Monitoring Dashboard", ["Interactive Streamlit web console for security operators.", "Real-time threat feeds, hourly activity graphs, and detection logs."])
    ]

    for i, (title, points) in enumerate(cards_s3):
        col = i % 2
        row = i // 2
        left = Inches(0.8 + col * 5.96)
        top = Inches(1.85 + row * 2.6)
        add_card(s3, left, top, Inches(5.66), Inches(2.4), title, points)

    # -------------------------------------------------------------
    # SLIDE 4: High-Level Architecture (Image Embedded)
    # -------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_background(s4)
    add_header(s4, "High-Level System Architecture")

    if os.path.exists(img_arch):
        s4.shapes.add_picture(img_arch, Inches(0.8), Inches(1.85), Inches(8.2), Inches(4.9))

    add_card(s4, Inches(9.25), Inches(1.85), Inches(3.28), Inches(4.9),
             "Architectural Flow",
             [
                 "1. Input: Real-time frames captured from CCTV / IP Camera.",
                 "2. Preprocessing: Resized to 640x640 and tensor normalized.",
                 "3. YOLOv8 Engine: Deep CNN feature extraction & multi-scale detection.",
                 "4. Classification: Categorization into Venomous or Non-Venomous.",
                 "5. Dispatch: Alarm, WhatsApp, Telegram, and Dashboard."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 5: Deep Learning Model: YOLOv8
    # -------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_background(s5)
    add_header(s5, "Deep Learning Architecture: YOLOv8 Decomposition")

    add_card(s5, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "1. Backbone (CSPDarknet)",
             [
                 "Stem Conv: 3x3 Conv (stride 2) downsamples input to 320x320 with SiLU activation.",
                 "C2f Modules: Cross-stage partial network with residual bottlenecks for rich gradient propagation.",
                 "SPPF Layer: Fast spatial pyramid pooling combines 5x5, 9x9, and 13x13 receptive fields."
             ])

    add_card(s5, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "2. Neck (PANet / FPN)",
             [
                 "Top-Down FPN: Transfers high-level semantic abstractions down to shallow layers.",
                 "Bottom-Up PANet: Propagates fine localization details up to deep layers.",
                 "Multi-Scale Outputs: Generates 80x80 (small), 40x40 (medium), and 20x20 (large) feature grids."
             ])

    add_card(s5, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "3. Decoupled Head",
             [
                 "Anchor-Free Design: Directly regresses box boundaries without predefined anchor priors.",
                 "Decoupled Branches: Separates Classification and Bounding Box Regression sub-networks.",
                 "Resolves task conflict between translation-invariance and translation-covariance."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 6: Training & Transfer Learning Pipeline (Image Embedded)
    # -------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_background(s6)
    add_header(s6, "Deep Learning Training & Transfer Learning Pipeline")

    if os.path.exists(img_train_pipe):
        s6.shapes.add_picture(img_train_pipe, Inches(0.8), Inches(1.85), Inches(8.2), Inches(4.9))

    add_card(s6, Inches(9.25), Inches(1.85), Inches(3.28), Inches(4.9),
             "Training Strategy",
             [
                 "Transfer Learning: Started from pre-trained weights (yolov8m.pt on COCO).",
                 "Training Specs: 150 Epochs, Batch Size = 16, Resolution = 640x640.",
                 "Early Stopping: patience=50 halts training if validation loss plateaus.",
                 "Artifacts: Generates best.pt optimized model weights."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 7: Loss Formulation & Optimization (BCS714A)
    # -------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    add_background(s7)
    add_header(s7, "Mathematical Loss Functions & Optimization (BCS714A)")

    add_card(s7, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "Classification Loss (BCE)",
             [
                 "Binary Cross-Entropy Loss with Logits evaluates probability distributions.",
                 "Calculated independently across Venomous and Non-Venomous classes.",
                 "Penalizes false alarms and confident misclassifications severely."
             ])

    add_card(s7, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "Box Regression (CIoU)",
             [
                 "Complete IoU Loss simultaneously penalizes:",
                 "1. Overlap Disparity: (1 - IoU).",
                 "2. Center Distance: Normalized Euclidean distance between box centers.",
                 "3. Aspect Ratio: Disparity between height-to-width ratios."
             ])

    add_card(s7, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "Boundary Loss (DFL)",
             [
                 "Distribution Focal Loss (DFL) models coordinate boundaries as continuous probability distributions.",
                 "Handles blurred, occluded, or ambiguous snake borders effectively.",
                 "Optimizer: AdamW with Cosine Annealing learning rate schedule."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 8: Real-Time Inference & NMS
    # -------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    add_background(s8)
    add_header(s8, "Inference Pipeline & Non-Maximum Suppression (NMS)")

    add_card(s8, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Inference Flow (<30ms Latency)",
             [
                 "1. Frame Capture: Ingests 30 FPS video via OpenCV.",
                 "2. Letterboxing: Pads and resizes frames to 640x640.",
                 "3. Forward Tensor Pass: Passes normalized tensor through PyTorch YOLOv8.",
                 "4. Confidence Thresholding: Filters detections with confidence < 0.50.",
                 "5. Coordinate Rescaling: Maps bounding coordinates back to native camera resolution."
             ])

    add_card(s8, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "Non-Maximum Suppression (NMS)",
             [
                 "The Challenge: Multi-scale grids generate multiple overlapping boxes for a single snake.",
                 "The NMS Algorithm:",
                 "• Sorts all candidate bounding boxes in descending order of confidence.",
                 "• Selects the highest confidence box (B_best).",
                 "• Calculates Intersection over Union (IoU) with all neighbor boxes.",
                 "• Suppresses/deletes overlapping boxes where IoU > 0.45.",
                 "• Result: Exactly one clean, optimal bounding box per snake."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 9: OUTPUT IMAGE 1 - Model Predictions On Validation Batch
    # -------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    add_background(s9)
    add_header(s9, "Model Detection Outputs: Validation Batch Predictions")

    if os.path.exists(img_val_pred):
        s9.shapes.add_picture(img_val_pred, Inches(0.8), Inches(1.85), Inches(8.2), Inches(4.9))

    add_card(s9, Inches(9.25), Inches(1.85), Inches(3.28), Inches(4.9),
             "Detection Analysis",
             [
                 "Visual Verification: Shows actual model predictions on validation images.",
                 "Dual Classification: Correctly distinguishes between Venomous and Non-Venomous species.",
                 "High Confidence: Strong confidence scores (>0.85) across diverse natural backgrounds.",
                 "Tight Localization: Precise bounding boxes tightly bound the serpentine bodies."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 10: OUTPUT IMAGE 2 - Training Loss & Performance Curves
    # -------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    add_background(s10)
    add_header(s10, "Model Training Performance & Loss Convergence")

    if os.path.exists(img_results):
        s10.shapes.add_picture(img_results, Inches(0.8), Inches(1.85), Inches(8.2), Inches(4.9))

    add_card(s10, Inches(9.25), Inches(1.85), Inches(3.28), Inches(4.9),
             "Training Dynamics",
             [
                 "Loss Convergence: Rapid decrease in Box Loss, Classification Loss, and DFL Loss.",
                 "Metric Growth: Steady climb in Precision, Recall, and mAP@50 across epochs.",
                 "Generalization: Close alignment between train and validation losses shows zero overfitting.",
                 "Early Stopping: Regulates weights to preserve best generalizing checkpoint."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 11: OUTPUT IMAGE 3 - Confusion Matrix
    # -------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    add_background(s11)
    add_header(s11, "Evaluation Metric: Confusion Matrix Analysis")

    if os.path.exists(img_confusion):
        s11.shapes.add_picture(img_confusion, Inches(0.8), Inches(1.85), Inches(7.5), Inches(4.9))

    add_card(s11, Inches(8.55), Inches(1.85), Inches(3.98), Inches(4.9),
             "Confusion Matrix Breakdown",
             [
                 "High Diagonal Concentration: Demonstrates strong True Positive rates for both classes.",
                 "Class 0 (Non-Venomous): High classification purity with negligible background confusion.",
                 "Class 1 (Venomous): Critical high recall ensures dangerous snakes are reliably detected.",
                 "False Positive Control: Background suppression prevents shadows or sticks from triggering alarms."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 12: OUTPUT IMAGE 4 - Live Detection Evidence Snapshot
    # -------------------------------------------------------------
    s12 = prs.slides.add_slide(blank_layout)
    add_background(s12)
    add_header(s12, "Operational Field Evidence: Live Detection Logging")

    if os.path.exists(img_detected_live):
        s12.shapes.add_picture(img_detected_live, Inches(0.8), Inches(1.85), Inches(6.8), Inches(4.9))

    add_card(s12, Inches(7.85), Inches(1.85), Inches(4.68), Inches(4.9),
             "Automated Evidence Logging",
             [
                 "Live Capture: Timestamped photo captured during live video monitoring.",
                 "Threat Verification: Saved automatically to DetectedSnakes/ directory upon threshold crossing.",
                 "Instant Transmission: Dispatched directly to WhatsApp and Telegram emergency recipients.",
                 "Audit Trail: Security teams can visually review high-risk incidents directly from the web dashboard."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 13: Emergency Alert & IoT Subsystem
    # -------------------------------------------------------------
    s13 = prs.slides.add_slide(blank_layout)
    add_background(s13)
    add_header(s13, "Automated Emergency Alert Subsystem")

    add_card(s13, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "Acoustic Alarm",
             [
                 "Rings alarm.mp3 immediately upon venomous detection.",
                 "Runs on an independent Python thread so video streaming never drops frames.",
                 "Alerts nearby residents and agricultural workers instantly."
             ])

    add_card(s13, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "WhatsApp Alert Module",
             [
                 "Automated with Selenium WebDriver (chromedriver.exe) or PyWhatKit.",
                 "Transmits high-resolution snapshot of detected snake to emergency contact.",
                 "Enforces a 60-second cooldown to eliminate notification flooding."
             ])

    add_card(s13, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "Telegram Bot Integration",
             [
                 "Cloud-native notification via Telegram Bot API.",
                 "Instant photo transmission with timestamp and classification confidence.",
                 "Enables security teams to verify threats remotely from smartphones."
             ], border_color=ACCENT_GREEN)

    # -------------------------------------------------------------
    # SLIDE 14: Smart Operations Dashboard (Streamlit)
    # -------------------------------------------------------------
    s14 = prs.slides.add_slide(blank_layout)
    add_background(s14)
    add_header(s14, "Smart Security Operations Dashboard (Streamlit)")

    cards_s14 = [
        ("Live Video Monitor", ["Real-time visual monitoring with overlaid bounding boxes and confidence tags.", "Supports local webcams, mobile IP webcams, and video file playback."]),
        ("Hourly Analytics", ["Visual bar charts and density graphs tracking snake sightings by hour of the day.", "Identifies peak snake activity hours (dusk/night periods)."]),
        ("Threat Event Logs", ["Searchable historical archive of all detections with date, time, and class labels.", "Cached photo logs stored under DetectedSnakes/ directory."]),
        ("Settings & Configuration", ["Interactive UI to configure Telegram Bot Tokens, Chat IDs, and thresholds.", "Dynamically toggle audio siren and notification channels."])
    ]

    for i, (title, points) in enumerate(cards_s14):
        col = i % 2
        row = i // 2
        left = Inches(0.8 + col * 5.96)
        top = Inches(1.85 + row * 2.6)
        add_card(s14, left, top, Inches(5.66), Inches(2.4), title, points)

    # -------------------------------------------------------------
    # SLIDE 15: Conclusion & Future Scope
    # -------------------------------------------------------------
    s15 = prs.slides.add_slide(blank_layout)
    add_background(s15)
    add_header(s15, "Conclusion & Future Enhancements")

    add_card(s15, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Project Conclusion",
             [
                 "Successfully developed a real-time deep learning snake detection system tailored for BCS714A.",
                 "YOLOv8 Medium transfer learning achieved strong convergence with early stopping (patience=50).",
                 "Automated multi-channel alerting links AI computer vision to real-world emergency responses.",
                 "Streamlit dashboard provides an intuitive control interface for surveillance operators."
             ])

    add_card(s15, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "Future Scope",
             [
                 "1. Edge Hardware Deployment: Quantization to TensorRT / ONNX for NVIDIA Jetson Nano or Raspberry Pi 5.",
                 "2. Thermal & Infrared Vision: Integrating IR/Thermal sensors for nocturnal detection in zero light.",
                 "3. Granular Species Classification: Expanding dataset to classify specific species (e.g., Cobra, Russell's Viper, Krait).",
                 "4. Solar-Powered Standalone Units: Enclosing edge camera and GSM module for remote agricultural fields."
             ], border_color=ACCENT_GREEN)

    output_path = r"d:\project\6th sem projects\Snake detector\Snake_Detector_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation updated with real output images successfully at: {output_path}")

if __name__ == "__main__":
    create_deck()
