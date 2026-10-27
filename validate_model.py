import os
import sys
import yaml

# Force disable weights_only check globally
import torch
_original_load = torch.load

def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = safe_load

from ultralytics import YOLO

def validate():
    # Prefer best.pt in runs/ or last.pt in DataSets/
    model_path = os.path.join('runs', 'detect', 'train', 'weights', 'best.pt')
    if not os.path.exists(model_path):
        model_path = os.path.join('DataSets', 'runs', 'detect', 'train', 'weights', 'last.pt')
    
    # Absolute paths for data
    base_dir = os.getcwd()
    dataset_dir = os.path.join(base_dir, 'DataSets')
    
    # Create a temporary absolute data.yaml
    temp_yaml = os.path.join(base_dir, 'temp_val_data.yaml')
    
    data_config = {
        'path': dataset_dir,
        'train': os.path.join(dataset_dir, 'train', 'images'),
        'val': os.path.join(dataset_dir, 'valid', 'images'),
        'test': os.path.join(dataset_dir, 'test', 'images'),
        'nc': 2,
        'names': ['Non-Venomous Snake', 'Venomous Snake']
    }
    
    with open(temp_yaml, 'w') as f:
        yaml.dump(data_config, f)

    print(f"🔍 Validating Model: {model_path}")
    print(f"📂 Config: {temp_yaml}")
    print("-" * 50)

    try:
        model = YOLO(model_path)
        metrics = model.val(data=temp_yaml, verbose=True)
        
        print("\n" + "=" * 50)
        print("📊 MODEL ACCURACY REPORT")
        print("=" * 50)
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall:    {metrics.box.mr:.4f}")
        print(f"mAP@50:    {metrics.box.map50:.4f}")
        print(f"mAP@50-95: {metrics.box.map:.4f}")
        print("=" * 50)
        
    except Exception as e:
        print(f"Validation failed: {e}")
    finally:
        if os.path.exists(temp_yaml):
            try:
                os.remove(temp_yaml)
            except Exception:
                pass

if __name__ == "__main__":
    validate()
