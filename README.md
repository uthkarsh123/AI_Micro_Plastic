# AI Microplastic Robot

This project is an AI-powered application for detecting microplastics in water images. It leverages a YOLOv8-based deep learning model and provides a user-friendly interface for uploading images, running detections, and visualizing results.

## Features

- **Image Upload**: Upload `.jpg`, `.jpeg`, or `.png` water images for analysis.
- **Microplastic Detection**: Detects and annotates microplastics using a trained YOLOv8 model.
- **Visualization**: Displays both the original and annotated images side by side.
- **Simulated Robot**: Integrates a simulated robot response to detections.
- **Configurable Confidence Threshold**: Adjust detection sensitivity via the UI.
- **Model Analytics Dashboard**: View precision, recall, mAP trends, training/validation losses, and confusion matrices.
- **On-Demand Validation**: Run fresh YOLO validation from the UI and regenerate evaluation artifacts.

## Project Structure

```
AI_MicroPlastic_Robot/
├── README.md
├── yolov8n.pt                # Pretrained YOLOv8 model
├── data/
│   └── microplastic_detection/
│       ├── data.yaml         # Dataset configuration
│       ├── train/            # Training images and labels
│       ├── valid/            # Validation images and labels
│       └── test/             # Test images and labels
├── models/
│   └── best.pt               # Trained model weights
├── runs/
│   └── detect/
│       └── microplastic_detection_v1/
│           ├── args.yaml
│           ├── results.csv
│           └── weights/
├── src/
│   ├── detect.py             # Detection logic
│   ├── simulate_robot.py     # Simulated robot logic
│   └── train_yolo.py         # Model training script
└── ui/
    └── app.py                # Streamlit web application
```

## Installation

1. **Clone the repository:**
   ```sh
   git clone <repository-url>
   cd AI_MicroPlastic_Robot
   ```

2. **(Optional) Create a virtual environment:**
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

## Usage

### Run the Streamlit App

```sh
streamlit run ui/app.py
```

- Upload a water image and view microplastic detection results.
- Adjust the confidence threshold in the sidebar.
- Switch to **Model Analytics** mode to inspect plots and confusion matrices.

### Model Analytics

In the app's **Model Analytics** mode you can:

- Select any run under `runs/detect/`
- View key metrics: precision, recall, mAP@50, mAP@50-95
- Visualize training curves and loss curves from `results.csv`
- Display `confusion_matrix.png` and `confusion_matrix_normalized.png`
- Trigger a fresh validation run (saved under `runs/detect/analytics_eval`)

### Train the Model

To retrain the YOLOv8 model on your dataset:

```sh
python src/train_yolo.py
```

Edit [`data/microplastic_detection/data.yaml`](data/microplastic_detection/data.yaml) to configure dataset paths if needed.

## Dataset

- Dataset configuration: [`data/microplastic_detection/data.yaml`](data/microplastic_detection/data.yaml)
- Images and labels are organized under `train/`, `valid/`, and `test/` folders.

## Acknowledgements

- Built with [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics.
- Dataset and project inspired by [Roboflow Universe](https://universe.roboflow.com/revati-chandekar/microplastic_detection/dataset/1).

---

*For questions or contributions, please open an issue or pull request!*