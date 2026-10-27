import torch

# Force disable weights_only check globally before importing ultralytics
# This fixes the PyTorch 2.6+ security error for local models
_original_load = torch.load

def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = safe_load

from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Load a Pre-trained Model (Transfer Learning)
    # Switched from 'n' (Nano) to 'm' (Medium) for better accuracy.
    # We use .pt to load pre-trained weights instead of .yaml (from scratch).
    model = YOLO("yolov8m.pt") 

    # 2. Train the Model
    # epochs=150: Give it more time to learn
    # imgsz=640: Standard high-res Input
    # patience=50: Stop if no improvement for 50 epochs (prevents overfitting)
    # batch=16: Reduced batch size slightly for Medium model to fit in memory
    results = model.train(
        data="data.yaml",
        epochs=150,
        imgsz=640,
        batch=16,
        patience=50,
        name='yolov8m_snake_custom',
        device='cpu', # Force CPU since no CUDA device found
        verbose=True
    )
    
    print("Training Complete! Best model saved in runs/detect/yolov8m_snake_custom/weights/best.pt")
