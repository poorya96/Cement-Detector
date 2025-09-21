
import os
import cv2
import random
import shutil
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Check CUDA availability
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"✅ Using device: {device}")

# 1. Define dataset YAML configuration
dataset_yaml = """ 
train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

nc: 1
names: ['cement']
"""

yaml_path = "cement_dataset.yaml"
with open(yaml_path, "w") as f:
    f.write(dataset_yaml)
print(f"📁 Dataset YAML created at {yaml_path}")

# 2. Load model and train it
model = YOLO('yolov8n.pt')  # Nano base model
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    device=device,
    batch=16,
    patience=10,
    name="cement_detector_yolov8n"
)

# 3. Evaluate model performance on validation set
metrics = model.val()
print("📊 Model evaluation results:")
print(f"mAP@0.5: {metrics.box.map50:.3f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.3f}")
print(f"Precision: {metrics.box.precision:.3f}")
print(f"Recall: {metrics.box.recall:.3f}")

# 4. Predict on entire test folder and save results
best_model = YOLO('runs/detect/cement_detector_yolov8n/weights/best.pt')
test_folder = 'dataset/images/test'

results = best_model.predict(
    source=test_folder,
    conf=0.25,
    device=device,
    save=True,
    agnostic_nms=True
)

# 5. Predict on a sample image
img_path = 'dataset/images/test/1.jpg'  # Sample image path
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

single_result = best_model.predict(img_rgb, conf=0.25, device=device, agnostic_nms=True)
boxes = single_result[0].boxes
n_boxes = len(boxes)

if n_boxes == 0:
    print("✅ No bags detected.")
else:
    print(f"✅ Number of detected bags: {n_boxes}")

plt.figure(figsize=(10, 8))
plt.imshow(img_rgb)
plt.axis('off')
plt.title(f"Cement Bags Detected: {n_boxes}" if n_boxes else "No Bags Detected")
plt.show()
