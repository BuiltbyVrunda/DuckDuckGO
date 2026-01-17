"""Create a small dummy dataset for testing the training pipeline"""
import os
import numpy as np
from PIL import Image
import json

# Create directory structure
base_dir = 'datasets/YouTubeCrash'
for split in ['train', 'test']:
    for category in ['accident', 'nonaccident']:
        os.makedirs(f'{base_dir}/{split}/{category}', exist_ok=True)

# Generate dummy images and labels
np.random.seed(42)

idx = 0
for split in ['train', 'test']:
    n_samples = 50 if split == 'train' else 20
    
    for category in ['accident', 'nonaccident']:
        for i in range(n_samples):
            # Create dummy RGB image with size 400x710 to match the expected preprocessing format
            img = np.random.randint(0, 255, (400, 710, 3), dtype=np.uint8)
            img_pil = Image.fromarray(img)
            
            filename = f'{idx:06d}'
            img_path = f'{base_dir}/{split}/{category}/{filename}.jpg'
            img_pil.save(img_path)
            
            # Create dummy label file with realistic structure matching the expected format
            ttc_value = np.random.uniform(0.1, 1.5) if category == 'accident' else np.random.uniform(2.0, 10.0)
            vehicle_label = 1 if category == 'accident' else 0
            
            label = {
                'vehicleInfo': [
                    {
                        'hashcode': f'vehicle_{idx}_{j}',
                        'x': float(100 + np.random.randint(-20, 20)),
                        'y': float(100 + np.random.randint(-20, 20)),
                        'width': float(50 + np.random.randint(-10, 10)),
                        'height': float(50 + np.random.randint(-10, 10)),
                        'vx': float(np.random.uniform(-5, 5)),
                        'vy': float(np.random.uniform(-5, 5)),
                        'ttc': float(ttc_value),
                        'label': int(vehicle_label),
                        'syntheticLabel': int(vehicle_label),
                        'adaptedLabel': int(vehicle_label),
                        'ctra': {
                            'x': float(100 + np.random.randint(-20, 20)),
                            'y': float(100 + np.random.randint(-20, 20)),
                            'vx': float(np.random.uniform(-5, 5)),
                            'vy': float(np.random.uniform(-5, 5)),
                            'ttc': float(ttc_value)
                        }
                    }
                    for j in range(np.random.randint(1, 4))  # 1-3 vehicles per frame
                ]
            }
            
            label_path = f'{base_dir}/{split}/{category}/{filename}.json'
            with open(label_path, 'w') as f:
                json.dump(label, f)
            
            idx += 1

print('Dummy dataset created successfully!')
print(f'Train samples: 100 (50 accident, 50 nonaccident)')
print(f'Test samples: 40 (20 accident, 20 nonaccident)')
