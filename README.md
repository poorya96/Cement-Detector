# Cement Bag Detection using YOLOv8

A computer vision project for detecting cement bags in images using YOLOv8 object detection model. This project includes training, evaluation, and inference pipelines for cement bag detection with automated report generation.

## 🎯 Project Overview

This project implements an automated cement bag detection system using the YOLOv8 architecture. It can:

- Train a custom YOLOv8 model on cement bag datasets
- Evaluate model performance with comprehensive metrics
- Generate predictions on test images
- Create detailed PDF reports with detection results
- Provide interactive annotation tools for dataset preparation

## 📁 Project Structure

```
cement/
├── dataset/                        # Main dataset directory
│   ├── images/                    # Image files organized by split
│   │   ├── train/                # Training images
│   │   ├── val/                  # Validation images
│   │   └── test/                 # Test images
│   └── labels/                   # YOLO format annotation files
│       ├── train/               # Training labels
│       ├── val/                 # Validation labels
│       └── test/                # Test labels
├── runs/                         # Training and inference results
│   └── detect/                  # YOLOv8 detection results
├── yolov8_env/                  # Python virtual environment
├── yolov8_cement_pipeline.py    # Main training and evaluation script
├── yolov8_generate_pdf_report.py # PDF report generation
├── yolov8.ipynb                 # Jupyter notebook for interactive analysis
├── 1.py                         # Interactive annotation tool
├── requirements.txt             # Python dependencies
├── dataset.yaml                 # YOLO dataset configuration
└── cement_dataset.yaml          # Alternative dataset configuration
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional but recommended)
- Virtual environment tool (venv, conda, etc.)

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd cement
```

2. Create and activate a virtual environment:

```bash
python -m venv yolov8_env
# On Windows:
yolov8_env\Scripts\activate
# On Linux/Mac:
source yolov8_env/bin/activate
```

3. Install required dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Preparation

1. Organize your images in the following structure:

   - `dataset/images/train/` - Training images
   - `dataset/images/val/` - Validation images
   - `dataset/images/test/` - Test images

2. Create corresponding YOLO format labels:

   - `dataset/labels/train/` - Training labels (.txt files)
   - `dataset/labels/val/` - Validation labels (.txt files)
   - `dataset/labels/test/` - Test labels (.txt files)

3. Use the interactive annotation tool if needed:

```bash
python 1.py
```

## 🏃‍♂️ Usage

### Training the Model

Run the complete training and evaluation pipeline:

```bash
python yolov8_cement_pipeline.py
```

This script will:

- Create the dataset configuration
- Train a YOLOv8 nano model for 50 epochs
- Evaluate the model on validation data
- Run predictions on test images
- Display performance metrics

### Generating PDF Reports

Create comprehensive PDF reports with detection results:

```bash
python yolov8_generate_pdf_report.py
```

This will generate a PDF report containing:

- Detection results for all test images
- Confidence scores and bounding boxes
- Overlap analysis between detections
- Summary statistics

### Interactive Analysis

Use the Jupyter notebook for step-by-step analysis:

```bash
jupyter notebook yolov8.ipynb
```

## 📊 Model Performance

The model reports the following metrics:

- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **mAP@0.5:0.95**: Mean Average Precision across IoU thresholds 0.5-0.95
- **Precision**: Ratio of true positive detections
- **Recall**: Ratio of detected objects to total objects

## 🛠️ Configuration

### Dataset Configuration (`cement_dataset.yaml`)

```yaml
train: dataset/images/train
val: dataset/images/val
test: dataset/images/test
nc: 1
names: ["cement"]
```

### Training Parameters

- **Model**: YOLOv8 Nano (yolov8n.pt)
- **Epochs**: 50
- **Image Size**: 640x640
- **Batch Size**: 16
- **Patience**: 10 (early stopping)
- **Confidence Threshold**: 0.25

## 📋 Requirements

```
ultralytics==8.0.197
torch==2.2.0+cpu
torchvision==0.17.0+cpu
torchaudio==2.2.0+cpu
numpy
opencv-python
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the detection framework
- The open-source computer vision community
- Contributors to the cement bag dataset

## 📞 Contact

For questions or support, please open an issue on GitHub or contact the project maintainers.

---

**Note**: Make sure to have a proper dataset with annotations in YOLO format before training the model. The quality and quantity of your training data will significantly impact model performance.
