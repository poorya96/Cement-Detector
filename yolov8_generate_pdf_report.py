
import os
import cv2
import torch
import matplotlib.pyplot as plt
from fpdf import FPDF
from glob import glob
from ultralytics import YOLO

# Set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load the trained YOLOv8 model
best_model = YOLO('runs/detect/cement_detector_yolov8n/weights/best.pt')

# Define test image folder and output PDF path
test_folder = 'dataset/images/test'
output_pdf_path = 'yolov8_test_results.pdf'

# Collect all image paths
image_paths = sorted(glob(os.path.join(test_folder, '*.jpg')) + glob(os.path.join(test_folder, '*.png')))

# Initialize PDF
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=10)

# Iterate through all test images
for img_path in image_paths:
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Run inference
    results = best_model.predict(img_rgb, conf=0.25, device=device, agnostic_nms=True)
    boxes = results[0].boxes
    n_boxes = len(boxes)

    # Save prediction result temporarily
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(img_rgb)
    ax.set_title(f"Detected Bags: {n_boxes}")
    ax.axis('off')
    temp_img_path = 'temp_result.jpg'
    fig.savefig(temp_img_path, bbox_inches='tight')
    plt.close(fig)

    # Analyze overlap: check if any two centers are close
    overlap_flag = "❌ No significant overlap"
    centers = []
    for box in boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = box[:4]
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = abs(centers[i][0] - centers[j][0])
            dy = abs(centers[i][1] - centers[j][1])
            if dx < 50 and dy < 50:  # Threshold for overlap
                overlap_flag = "⚠️ Possible overlap detected"
                break

    # Add results to PDF
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Image: {os.path.basename(img_path)}", ln=1)
    pdf.cell(200, 10, txt=f"Detected cement bags: {n_boxes}", ln=1)
    pdf.cell(200, 10, txt=f"Overlap status: {overlap_flag}", ln=1)
    pdf.image(temp_img_path, x=10, y=40, w=pdf.w - 20)

# Save the PDF
pdf.output(output_pdf_path)
print(f"✅ PDF saved at: {output_pdf_path}")
