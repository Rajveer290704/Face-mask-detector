# 😷 MaskVision — AI Face Mask Detection System

An AI-powered Face Mask Detection System that detects human faces and classifies whether a person is wearing a mask correctly, wearing it improperly, or not wearing a mask.

Built using **Python, TensorFlow, MobileNetV2, OpenCV, YuNet, and Streamlit**, MaskVision supports image-based detection, real-time webcam detection, video analysis, and model performance analytics.

## 🚀 Features

- **Image Detection:** Upload an image and detect faces with their mask classifications.
- **Live Webcam Detection:** Perform real-time face detection and mask classification using a webcam.
- **Video Detection:** Upload videos, process detected faces, and download annotated output videos.
- **Prediction Smoothing:** Reduce frame-to-frame prediction fluctuations.
- **Face Tracking:** Associate detections across consecutive frames using IoU matching.
- **Analytics Dashboard:** Visualize model accuracy, precision, recall, F1-score, confusion matrix, and dataset distribution.
- **Three-Class Classification:** Identify correctly worn masks, improperly worn masks, and faces without masks.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model development |
| MobileNetV2 | Transfer-learning-based image classifier |
| OpenCV | Image processing and face detection |
| YuNet | Face detection |
| NumPy | Numerical operations |
| Pandas | Dataset and evaluation analysis |
| Streamlit | Interactive web application |
| Streamlit-WebRTC | Real-time webcam streaming |
| FFmpeg | Video encoding and H.264 conversion |
| Scikit-learn | Model evaluation and classification metrics |
| Matplotlib | Evaluation visualizations |

## 🧠 Model Architecture

The project uses a two-stage detection pipeline:

**Stage 1 — Face Detection**

YuNet detects faces in the input image, webcam frame, or video frame and returns their bounding boxes.

**Stage 2 — Mask Classification**

Each detected face is cropped, resized to 224 × 224 pixels, and passed to a MobileNetV2-based classifier.

The classifier predicts one of three classes:

| Class | Description |
|---|---|
| `with_mask` | Face wearing a mask correctly |
| `improper_mask` | Face wearing a mask incorrectly |
| `without_mask` | Face without a mask |

The prediction smoother averages recent probability predictions to reduce unstable classifications across video frames.

## 📂 Project Structure

```text
Mask-Detection-System/
│
├── app/
│   ├── streamlit_app.py
│   └── components/
│       ├── image_detection.py
│       ├── webcam.py
│       ├── video_detection.py
│       └── analytics.py
│
├── dataset/
│   ├── raw/
│   │   ├── images/
│   │   └── annotations/
│   └── processed/
│       ├── train/
│       ├── val/
│       ├── test/
│       └── all_faces/
│
├── models/
│   ├── mask_classifier.keras
│   └── face_detector/
│       └── face_detection_yunet_2023mar.onnx
│
├── notebooks/
│   └── model_training.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── dataset_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── face_detector.py
│   ├── predictor.py
│   ├── prediction_smoother.py
│   └── visualization.py
│
├── outputs/
│   ├── graphs/
│   ├── confusion_matrix.png
│   └── demo_images/
│
├── tests/
├── requirements.txt
├── config.py
└── README.md
```

## 📊 Dataset

The project uses the Face Mask Detection dataset from Kaggle.

**Dataset:** [Face Mask Detection — Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

The original dataset contains images with Pascal VOC XML annotations.

The preprocessing pipeline:
1. Reads image annotations from XML files.
2. Extracts individual face bounding boxes.
3. Crops faces from original images.
4. Maps annotations into three classification categories.
5. Splits the cropped faces into training, validation, and testing sets by original image to avoid data leakage.

### Dataset Distribution

| Class | Number of Face Images |
|---|---:|
| With Mask | 3,232 |
| Without Mask | 717 |
| Improper Mask | 123 |
| **Total** | **4,072** |

### Dataset Split

| Split | Images |
|---|---:|
| Training | 2,929 |
| Validation | 540 |
| Testing | 603 |
| **Total** | **4,072** |

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Mask-Detection-System
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a virtual environment

Windows:

```powershell
python -m venv env
env\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the Kaggle dataset and arrange the original images and XML annotations inside:

```text
dataset/raw/images/
dataset/raw/annotations/
```

Run the preprocessing script:

```powershell
python -m src.preprocessing
```

### 5. Train the model

```powershell
python -m src.train
```

### 6. Evaluate the model

```powershell
python -m src.evaluate
```

The trained classifier and evaluation outputs are saved in the project's model and output directories.

## ▶️ Run the Application

Start the Streamlit application from the project root:

```powershell
streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

The application provides five sections:

1. Dashboard
2. Image Detection
3. Live Webcam
4. Video Detection
5. Analytics

## 📈 Model Performance

The trained MobileNetV2 classifier was evaluated on 603 held-out test images.

### Overall Results

| Metric | Result |
|---|---:|
| Test Accuracy | 88.23% |
| Test Loss | 0.3229 |
| Macro Precision | 68.20% |
| Macro Recall | 79.51% |
| Macro F1-Score | 71.93% |
| Weighted F1-Score | 89.10% |

### Class-wise Results

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| With Mask | 97.67% | 86.90% | 91.97% |
| Improper Mask | 28.12% | 56.25% | 37.50% |
| Without Mask | 78.80% | 95.39% | 86.31% |

### Model Evaluation

The model performs strongly on correctly worn masks and faces without masks. However, classification of improperly worn masks remains a limitation because this category has substantially fewer training examples.

Further improvements can focus on increasing representative samples, improving class balance, and evaluating additional augmentation strategies.

## 🔄 Detection Workflow

```text
Input Image / Webcam / Video
             |
             v
       Frame Extraction
             |
             v
       YuNet Face Detection
             |
             v
       Face Bounding Boxes
             |
             v
       Face Cropping
             |
             v
      Resize to 224 x 224
             |
             v
    MobileNetV2 Classifier
             |
             v
      Prediction Smoothing
             |
             v
     Classification Labels
             |
             v
    Annotated Output Display
```

## 🔮 Future Improvements

- Improve classification performance for improperly worn masks.
- Optimize real-time webcam inference speed.
- Improve face tracking in crowded environments.
- Experiment with additional deep learning architectures.
- Improve video-processing efficiency.
- Add more detailed detection analytics.
- Explore deployment on cloud platforms.

## ⚠️ Limitations

- Detection accuracy depends on face visibility, image quality, lighting, and camera conditions.
- Small or partially occluded faces may be difficult to classify.
- The improperly worn mask category has limited training examples.
- Webcam performance depends on available hardware and processing resources.

## 👨‍💻 Author

**[Your Name]**

AI/ML Project — Face Mask Detection System

## 📄 License

Add the project's chosen open-source license here before distributing the repository.
