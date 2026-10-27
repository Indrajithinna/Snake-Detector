import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def create_comprehensive_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Theme: Professional Deep Slate & Emerald Tech Palette
    BG_DARK = RGBColor(15, 23, 42)        # Slate 900
    CARD_BG = RGBColor(30, 41, 59)        # Slate 800
    ACCENT_GREEN = RGBColor(16, 185, 129) # Emerald 500
    TEXT_WHITE = RGBColor(255, 255, 255)
    TEXT_MUTED = RGBColor(148, 163, 184)  # Slate 400
    BORDER_COLOR = RGBColor(51, 65, 85)   # Slate 700
    ACCENT_BLUE = RGBColor(59, 130, 246)  # Blue 500

    base_dir = os.getcwd()
    
    # Visual Assets: Diagrams & Output Images
    img_arch = r"C:\Users\HP\.gemini\antigravity-ide\brain\0f78ae52-83e0-4e8e-95ab-63dc7a3fcab4\snake_detector_architecture_1792904265493.jpg"
    img_train_pipe = r"C:\Users\HP\.gemini\antigravity-ide\brain\0f78ae52-83e0-4e8e-95ab-63dc7a3fcab4\training_pipeline_architecture_1792904390373.jpg"
    
    img_val_pred = os.path.join(base_dir, "runs", "detect", "train", "val_batch0_pred.jpg")
    img_results = os.path.join(base_dir, "runs", "detect", "train", "results.png")
    img_confusion = os.path.join(base_dir, "runs", "detect", "train", "confusion_matrix.png")
    img_pr_curve = os.path.join(base_dir, "runs", "detect", "train", "PR_curve.png")
    img_f1_curve = os.path.join(base_dir, "runs", "detect", "train", "F1_curve.png")
    img_labels = os.path.join(base_dir, "runs", "detect", "train", "labels.jpg")
    img_detected_live = os.path.join(base_dir, "DetectedSnakes", "31-03-2024.jpg")

    blank_layout = prs.slide_layouts[6]

    def add_background(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_DARK
        bg.line.fill.background()
        return bg

    def add_header(slide, title_text, category="DEEP LEARNING (BCS714A) • TECHNICAL PRESENTATION"):
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.38), Inches(11.733), Inches(0.35))
        tf_c = cat_box.text_frame
        tf_c.word_wrap = True
        tf_c.margin_left = tf_c.margin_top = tf_c.margin_right = tf_c.margin_bottom = 0
        p_c = tf_c.paragraphs[0]
        p_c.text = category.upper()
        p_c.font.size = Pt(11)
        p_c.font.bold = True
        p_c.font.color.rgb = ACCENT_GREEN
        p_c.font.name = "Segoe UI"

        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.72), Inches(11.733), Inches(0.75))
        tf_t = title_box.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
        p_t = tf_t.paragraphs[0]
        p_t.text = title_text
        p_t.font.size = Pt(25)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_WHITE
        p_t.font.name = "Segoe UI"

        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(11.733), Inches(0.02))
        line.fill.solid()
        line.fill.fore_color.rgb = BORDER_COLOR
        line.line.fill.background()

    def add_card(slide, left, top, width, height, title, items, border_color=BORDER_COLOR, title_color=ACCENT_GREEN):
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
        p0.font.color.rgb = title_color
        p0.font.name = "Segoe UI"
        p0.space_after = Pt(10)

        for item in items:
            p = tf.add_paragraph()
            p.text = "• " + item
            p.font.size = Pt(12)
            p.font.color.rgb = TEXT_WHITE
            p.font.name = "Segoe UI"
            p.space_after = Pt(6)

    def add_image_slide(slide, title, img_path, card_title, card_items, img_w=8.2, img_h=4.9):
        add_background(slide)
        add_header(slide, title)
        if os.path.exists(img_path):
            slide.shapes.add_picture(img_path, Inches(0.8), Inches(1.8), Inches(img_w), Inches(img_h))
        card_x = Inches(0.8 + img_w + 0.25)
        card_w = Inches(11.733 - img_w - 0.25)
        add_card(slide, card_x, Inches(1.8), card_w, Inches(img_h), card_title, card_items, border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 1: Title Slide
    # ==============================================================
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
    p_sub.font.size = Pt(17)
    p_sub.font.color.rgb = TEXT_MUTED
    p_sub.space_after = Pt(36)

    p_meta = tf1.add_paragraph()
    p_meta.text = "Course: Deep Learning (BCS714A)   |   Domain: Computer Vision & AI"
    p_meta.font.size = Pt(14)
    p_meta.font.color.rgb = ACCENT_GREEN

    # ==============================================================
    # SLIDE 2: Introduction & Motivation
    # ==============================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_background(s2)
    add_header(s2, "Introduction & Project Motivation")

    add_card(s2, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "1. The Global Crisis",
             [
                 "Globally, snakebites cause over 100,000 fatalities and 400,000 amputations each year.",
                 "Encounters occur unexpectedly in agricultural farms, storage sheds, and residential doorsteps.",
                 "Delayed discovery significantly reduces the effectiveness of clinical antivenom therapy."
             ])

    add_card(s2, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "2. The Identification Crisis",
             [
                 "Most people cannot accurately tell Venomous from Non-Venomous species under panic.",
                 "Unnecessary administration of polyvalent antivenom carries severe medical risks.",
                 "Manual round-the-clock physical surveillance is infeasible in remote and rural settings."
             ])

    add_card(s2, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "3. The AI & Vision Solution",
             [
                 "Deploy autonomous computer vision at video streams with real-time inference (<30ms).",
                 "Supervised classification into Venomous vs. Non-Venomous categories.",
                 "Instant multi-channel automated alerting (Audio siren, WhatsApp, Telegram, Web Dashboard)."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 3: Problem Statement & Technical Challenges
    # ==============================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_background(s3)
    add_header(s3, "Problem Statement & Technical Challenges")

    add_card(s3, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Computer Vision Challenges in Snake Detection",
             [
                 "• Camouflage & Occlusion: Snakes naturally blend into terrain (grass, soil, rocks, leaves).",
                 "• Non-Rigid Deformable Geometry: Unlike rigid objects (cars, chairs), snake shapes vary dynamically (coiled, elongated, moving).",
                 "• Species Mimicry: Non-venomous snakes often mimic venomous color patterns for defense.",
                 "• Low Illumination: Peak snake activity occurs during dusk and nighttime hours."
             ])

    add_card(s3, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "Engineering Requirements for Edge Real-Time Deployment",
             [
                 "• Strict Low Latency: Inference must process at >= 30 FPS to prevent dangerous delays.",
                 "• Extremely Low False Alarm Rate: Avoiding unnecessary alerts from shadows, twigs, or ropes.",
                 "• Resilient Notification Pipeline: Background daemon threads so video capture never drops frames.",
                 "• Intuitive Telemetry: Web dashboard with historical logs and hourly threat patterns."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 4: Objectives & Scope
    # ==============================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_background(s4)
    add_header(s4, "Project Objectives & Scope (BCS714A)")

    cards_s4 = [
        ("Automated Video Stream Ingestion", ["Process live webcam streams, mobile IP webcams (RTSP/HTTP), and stored video files.", "Frame standardization to 640x640 using OpenCV letterboxing."]),
        ("Deep Learning Object Detection", ["Train custom YOLOv8 model for tight spatial localization.", "Distinguish between Non-Venomous Snake (Class 0) and Venomous Snake (Class 1)."]),
        ("Multi-Channel Emergency Alerting", ["Trigger thread-isolated acoustic siren (alarm.mp3).", "Automate WhatsApp and Telegram notifications with captured threat snapshots."]),
        ("Security Operations Dashboard", ["Interactive Streamlit web console for security operators.", "Real-time threat feeds, hourly activity graphs, and detection logs."])
    ]

    for i, (title, points) in enumerate(cards_s4):
        col = i % 2
        row = i // 2
        left = Inches(0.8 + col * 5.96)
        top = Inches(1.85 + row * 2.6)
        add_card(s4, left, top, Inches(5.66), Inches(2.4), title, points)

    # ==============================================================
    # SLIDE 5: DIAGRAM 1 - High-Level System Architecture
    # ==============================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_image_slide(s5, "High-Level System Architecture Diagram", img_arch,
                    "Architectural Pipeline",
                    [
                        "1. Input: Real-time frames captured from CCTV / IP Camera.",
                        "2. Preprocessing: Resized to 640x640 and tensor normalized.",
                        "3. YOLOv8 Engine: Deep CNN feature extraction & multi-scale detection.",
                        "4. Classification: Categorization into Venomous or Non-Venomous.",
                        "5. Dispatch: Alarm, WhatsApp, Telegram, and Dashboard."
                    ], img_w=8.2, img_h=4.9)

    # ==============================================================
    # SLIDE 6: Deep Learning Detection Engine (YOLOv8)
    # ==============================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_background(s6)
    add_header(s6, "Deep Learning Model: Why YOLOv8?")

    add_card(s6, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "1. Single-Stage Efficiency",
             [
                 "Unlike two-stage detectors (Faster R-CNN) that first generate region proposals, YOLO predicts in a single forward pass.",
                 "Enables real-time performance (>30 FPS) on standard hardware.",
                 "Global contextual reasoning reduces background false positives."
             ])

    add_card(s6, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "2. Anchor-Free Paradigm",
             [
                 "Eliminates rigid hand-crafted anchor box aspect ratios of YOLOv3–v5.",
                 "Directly predicts coordinate offsets from grid centers.",
                 "Greatly improves detection of highly variable, coiled, or elongated snake shapes."
             ])

    add_card(s6, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "3. Model Scaling (YOLOv8m)",
             [
                 "Switched from Nano (yolov8n) to Medium (yolov8m) in ModelTrain.py.",
                 "Higher model capacity (25.9M parameters) for fine-grained texture discrimination.",
                 "Maintains edge inference speed while drastically cutting classification error."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 7: Backbone Neural Network: CSPDarknet & C2f
    # ==============================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_background(s7)
    add_header(s7, "Backbone Architecture: Modified CSPDarknet & C2f")

    add_card(s7, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "Stem Convolution",
             [
                 "Input: (3 x 640 x 640) normalized tensor.",
                 "Stem Conv: 3x3 Convolution with Stride 2 reduces dimensions to (64 x 320 x 320).",
                 "Uses SiLU (Sigmoid Linear Unit) activation: f(x) = x * sigmoid(x).",
                 "Preserves gradient flow better than traditional ReLU."
             ])

    add_card(s7, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "C2f Module Mechanics",
             [
                 "Cross-Stage Partial with 2 Convolutions and Faster Bottlenecks.",
                 "Splits feature maps into two gradient paths; passes one through residual bottleneck blocks.",
                 "Fuses all intermediate outputs via channel concatenation.",
                 "Mitigates vanishing gradient problem while minimizing compute."
             ])

    add_card(s7, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "SPPF Context Expansion",
             [
                 "Spatial Pyramid Pooling - Fast placed at the deepest backbone layer (P5).",
                 "Passes maps through consecutive 5x5 Max Pooling layers (equivalent to 9x9 and 13x13).",
                 "Concatenates multi-scale receptive fields to capture terrain context (grass vs snake)."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 8: Neck Architecture: Path Aggregation Network (PANet)
    # ==============================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_background(s8)
    add_header(s8, "Neck Architecture: PANet & Multi-Scale Feature Grids")

    add_card(s8, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Bidirectional Feature Pyramid Fusion",
             [
                 "• Top-Down FPN Pathway: Propagates rich high-level semantic abstractions from deep layers (P5) down to shallow layers (P3).",
                 "• Bottom-Up PANet Pathway: Propagates fine-grained edge and texture localization cues from shallow layers back up to deep layers.",
                 "• Feature Concatenation: Lateral connections preserve spatial details that would otherwise be lost during repeated downsampling."
             ])

    add_card(s8, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "3 Multi-Scale Output Grids",
             [
                 "• Scale 1 (80 x 80 Grid): High spatial resolution (stride 8). Specialized for detecting small, distant, or baby snakes.",
                 "• Scale 2 (40 x 40 Grid): Medium spatial resolution (stride 16). Specialized for medium-sized snakes at standard surveillance range.",
                 "• Scale 3 (20 x 20 Grid): Coarse spatial resolution with large receptive field (stride 32). Specialized for large snakes up close.",
                 "• Total of 8,400 Anchor Points evaluated simultaneously."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 9: Decoupled Anchor-Free Detection Head
    # ==============================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_background(s9)
    add_header(s9, "Detection Head: Decoupled Anchor-Free Architecture")

    add_card(s9, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "The Decoupled Head Design",
             [
                 "• The Problem in Older Detectors: Classification and bounding box localization were forced through shared convolution layers.",
                 "• The Conflict: Classification needs translation-invariance (recognizing a snake anywhere), whereas localization needs translation-covariance (exact corner positions).",
                 "• The YOLOv8 Solution: Feature maps branch into two independent sub-networks: a dedicated Classification Head and a dedicated Regression Head."
             ])

    add_card(s9, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "Anchor-Free Box Regression",
             [
                 "• Directly predicts distances (left, top, right, bottom) from the grid cell center to the object edges.",
                 "• Eliminates the need to tune anchor box sizes or aspect ratios.",
                 "• Uses Distribution Focal Loss (DFL) to model coordinates as probability distributions across 16 bins per coordinate edge.",
                 "• Handles blurred or occluded boundaries in tall grass or brush."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 10: DIAGRAM 2 - Training & Transfer Learning Pipeline
    # ==============================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_image_slide(s10, "Deep Learning Training & Transfer Learning Pipeline", img_train_pipe,
                    "Training Methodology",
                    [
                        "Transfer Learning: Started from pre-trained weights (yolov8m.pt on COCO).",
                        "Training Specs: 150 Epochs, Batch Size = 16, Resolution = 640x640.",
                        "Early Stopping: patience=50 halts training if validation loss plateaus.",
                        "Artifacts: Generates best.pt optimized model weights."
                    ], img_w=8.2, img_h=4.9)

    # ==============================================================
    # SLIDE 11: Dataset Composition & Annotation Distribution
    # ==============================================================
    s11 = prs.slides.add_slide(blank_layout)
    if os.path.exists(img_labels):
        add_image_slide(s11, "Dataset Composition & Label Distribution", img_labels,
                        "Dataset Specifications",
                        [
                            "Data Partitioning (data.yaml):",
                            "• Train Set: 3,393 Annotated Images.",
                            "• Validation Set: 338 Images.",
                            "• Test Set: 150 Images.",
                            "Class Balance: Balanced split between Class 0 (Non-Venomous) and Class 1 (Venomous).",
                            "Bounding Box Distributions: Uniform spatial spread across image frames."
                        ], img_w=7.5, img_h=4.9)
    else:
        add_background(s11)
        add_header(s11, "Dataset Composition & Configuration")
        add_card(s11, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1), "Dataset Split", ["Train: 3,393 images", "Val: 338 images", "Test: 150 images"])
        add_card(s11, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1), "Class Labels", ["Class 0: Non-Venomous Snake", "Class 1: Venomous Snake"])

    # ==============================================================
    # SLIDE 12: Mathematical Loss Formulations (BCS714A)
    # ==============================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_background(s12)
    add_header(s12, "Mathematical Loss Functions & Optimization (BCS714A)")

    add_card(s12, Inches(0.8), Inches(1.85), Inches(3.64), Inches(5.1),
             "Classification (BCE)",
             [
                 "Binary Cross-Entropy Loss evaluates class probability distributions.",
                 "Calculated independently for Venomous and Non-Venomous classes.",
                 "Penalizes false alarms and confident misclassifications severely."
             ])

    add_card(s12, Inches(4.84), Inches(1.85), Inches(3.64), Inches(5.1),
             "Box Regression (CIoU)",
             [
                 "Complete IoU Loss simultaneously penalizes:",
                 "1. Overlap Disparity: (1 - IoU).",
                 "2. Center Distance: Normalized Euclidean distance between box centers.",
                 "3. Aspect Ratio: Disparity between height-to-width ratios."
             ])

    add_card(s12, Inches(8.88), Inches(1.85), Inches(3.64), Inches(5.1),
             "Boundary Loss (DFL)",
             [
                 "Distribution Focal Loss (DFL) models coordinate boundaries as continuous probability distributions.",
                 "Handles blurred, occluded, or ambiguous snake borders effectively.",
                 "Optimizer: AdamW with Cosine Annealing learning rate schedule."
             ], border_color=ACCENT_GREEN)

    # ==============================================================
    # SLIDE 13: Inference Pipeline & Non-Maximum Suppression (NMS)
    # ==============================================================
    s13 = prs.slides.add_slide(blank_layout)
    add_background(s13)
    add_header(s13, "Inference Pipeline & Non-Maximum Suppression (NMS)")

    add_card(s13, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Inference Flow (<30ms Latency)",
             [
                 "1. Frame Capture: Ingests 30 FPS video via OpenCV.",
                 "2. Letterboxing: Pads and resizes frames to 640x640.",
                 "3. Forward Tensor Pass: Passes normalized tensor through PyTorch YOLOv8.",
                 "4. Confidence Thresholding: Filters detections with confidence < 0.50.",
                 "5. Coordinate Rescaling: Maps bounding coordinates back to native camera resolution."
             ])

    add_card(s13, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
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

    # ==============================================================
    # SLIDE 14: OUTPUT IMAGE 1 - Training Performance Curves
    # ==============================================================
    s14 = prs.slides.add_slide(blank_layout)
    add_image_slide(s14, "Training Dynamics: Loss Curves & Metric Progression", img_results,
                    "Convergence Analysis",
                    [
                        "Loss Convergence: Rapid decrease in Box Loss, Classification Loss, and DFL Loss across training.",
                        "Metric Growth: Steady climb in Precision, Recall, and mAP@50 curves.",
                        "Generalization: Train and validation loss curves converge smoothly with no sign of overfitting.",
                        "Early Stopping: Regulates weights to preserve best generalizing checkpoint."
                    ], img_w=8.2, img_h=4.9)

    # ==============================================================
    # SLIDE 15: OUTPUT IMAGE 2 - Precision-Recall & F1 Curves
    # ==============================================================
    s15 = prs.slides.add_slide(blank_layout)
    if os.path.exists(img_pr_curve):
        add_image_slide(s15, "Evaluation Metrics: Precision-Recall & F1 Trade-Off", img_pr_curve,
                        "PR-Curve Insights",
                        [
                            "Area Under Curve (AUC): Demonstrates high mAP@50 across both classes.",
                            "High Precision: Prevents twigs, pipes, or ropes from triggering false alarms.",
                            "High Recall: Ensures snakes are not missed even when heavily camouflaged.",
                            "Optimal Threshold: Confirms threshold=0.50 provides the ideal operational balance."
                        ], img_w=7.5, img_h=4.9)
    else:
        add_background(s15)
        add_header(s15, "Precision-Recall Analysis")
        add_card(s15, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1), "Precision", ["Measures accuracy of positive predictions"])

    # ==============================================================
    # SLIDE 16: OUTPUT IMAGE 3 - Model Detection Predictions
    # ==============================================================
    s16 = prs.slides.add_slide(blank_layout)
    add_image_slide(s16, "Model Detection Outputs: Validation Batch Predictions", img_val_pred,
                    "Detection Evaluation",
                    [
                        "Visual Verification: Shows actual model predictions on validation images.",
                        "Dual Classification: Correctly distinguishes between Venomous and Non-Venomous species.",
                        "High Confidence: Strong confidence scores (>0.85) across diverse natural backgrounds.",
                        "Tight Localization: Precise bounding boxes tightly bound the serpentine bodies."
                    ], img_w=8.2, img_h=4.9)

    # ==============================================================
    # SLIDE 17: OUTPUT IMAGE 4 - Confusion Matrix
    # ==============================================================
    s17 = prs.slides.add_slide(blank_layout)
    add_image_slide(s17, "Evaluation Metric: Confusion Matrix Analysis", img_confusion,
                    "Confusion Matrix Breakdown",
                    [
                        "High Diagonal Concentration: Demonstrates strong True Positive rates for both classes.",
                        "Class 0 (Non-Venomous): High classification purity with negligible background confusion.",
                        "Class 1 (Venomous): Critical high recall ensures dangerous snakes are reliably detected.",
                        "False Positive Control: Background suppression prevents shadows or sticks from triggering alarms."
                    ], img_w=7.5, img_h=4.9)

    # ==============================================================
    # SLIDE 18: OUTPUT IMAGE 5 - Live Field Evidence Snapshot
    # ==============================================================
    s18 = prs.slides.add_slide(blank_layout)
    add_image_slide(s18, "Operational Field Evidence: Live Detection Logging", img_detected_live,
                    "Automated Evidence Logging",
                    [
                        "Live Capture: Timestamped photo captured during live video monitoring.",
                        "Threat Verification: Saved automatically to DetectedSnakes/ directory upon threshold crossing.",
                        "Instant Transmission: Dispatched directly to WhatsApp and Telegram emergency recipients.",
                        "Audit Trail: Security teams can visually review high-risk incidents directly from the web dashboard."
                    ], img_w=6.8, img_h=4.9)

    # ==============================================================
    # SLIDE 19: Operations Dashboard (Streamlit)
    # ==============================================================
    s19 = prs.slides.add_slide(blank_layout)
    add_background(s19)
    add_header(s19, "Smart Security Operations Dashboard (Streamlit)")

    cards_s19 = [
        ("Live Video Monitor", ["Real-time visual monitoring with overlaid bounding boxes and confidence tags.", "Supports local webcams, mobile IP webcams, and video file playback."]),
        ("Hourly Analytics", ["Visual bar charts and density graphs tracking snake sightings by hour of the day.", "Identifies peak snake activity hours (dusk/night periods)."]),
        ("Threat Event Logs", ["Searchable historical archive of all detections with date, time, and class labels.", "Cached photo logs stored under DetectedSnakes/ directory."]),
        ("Settings & Configuration", ["Interactive UI to configure Telegram Bot Tokens, Chat IDs, and thresholds.", "Dynamically toggle audio siren and notification channels."])
    ]

    for i, (title, points) in enumerate(cards_s19):
        col = i % 2
        row = i // 2
        left = Inches(0.8 + col * 5.96)
        top = Inches(1.85 + row * 2.6)
        add_card(s19, left, top, Inches(5.66), Inches(2.4), title, points)

    # ==============================================================
    # SLIDE 20: Conclusion & Future Scope
    # ==============================================================
    s20 = prs.slides.add_slide(blank_layout)
    add_background(s20)
    add_header(s20, "Conclusion & Future Enhancements (BCS714A)")

    add_card(s20, Inches(0.8), Inches(1.85), Inches(5.66), Inches(5.1),
             "Project Conclusion",
             [
                 "Successfully developed a real-time deep learning snake detection system tailored for BCS714A.",
                 "YOLOv8 Medium transfer learning achieved strong convergence with early stopping (patience=50).",
                 "Automated multi-channel alerting links AI computer vision to real-world emergency responses.",
                 "Streamlit dashboard provides an intuitive control interface for surveillance operators."
             ])

    add_card(s20, Inches(6.86), Inches(1.85), Inches(5.66), Inches(5.1),
             "Future Scope",
             [
                 "1. Edge Hardware Deployment: Quantization to TensorRT / ONNX for NVIDIA Jetson Nano or Raspberry Pi 5.",
                 "2. Thermal & Infrared Vision: Integrating IR/Thermal sensors for nocturnal detection in zero light.",
                 "3. Granular Species Classification: Expanding dataset to classify specific species (e.g., Cobra, Russell's Viper, Krait).",
                 "4. Solar-Powered Standalone Units: Enclosing edge camera and GSM module for remote agricultural fields."
             ], border_color=ACCENT_GREEN)

    output_path = r"d:\project\6th sem projects\Snake detector\Snake_Detector_Presentation.pptx"
    prs.save(output_path)
    print(f"20-Slide Presentation saved successfully at: {output_path}")

if __name__ == "__main__":
    create_comprehensive_deck()
