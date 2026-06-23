# 🔬 DermAI – Skin Disease Detection System
**AI Internship Project 4 · Deep Learning · Transfer Learning**

---

## 📌 Overview

An end-to-end skin disease classification system using **Convolutional Neural Networks (CNN)** with **Transfer Learning (ResNet50)**. The system detects **23 dermatological conditions** from skin images via a clean web interface.

---

## 🗂 Project Structure

```
skin_disease_detection/
├── app.py              # Flask web application & prediction API
├── train_model.py      # Model training script (CNN + Transfer Learning)
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Web UI (drag-and-drop image upload)
├── model/
│   ├── skin_disease_model.h5   # Trained model (after training)
│   └── class_indices.json      # Class label mapping
└── uploads/            # Temporary image upload folder
```

---

## 🧠 Model Architecture

| Component         | Detail                              |
|-------------------|-------------------------------------|
| Base Model        | ResNet50 (pre-trained on ImageNet)  |
| Input Shape       | 224 × 224 × 3                       |
| Classifier Head   | GAP → BN → Dense(512) → Dropout(0.5) → Dense(256) → Dropout(0.3) → Softmax(23) |
| Training Strategy | 2-phase: frozen base → fine-tuning  |
| Optimizer         | Adam (lr=1e-4 → 1e-5 for fine-tune) |
| Loss              | Categorical Crossentropy            |
| Metrics           | Accuracy, Top-3 Accuracy            |

---

## 🗃 Disease Categories (23 Classes)

1. Acne and Rosacea
2. Actinic Keratosis / Basal Cell Carcinoma
3. Atopic Dermatitis
4. Bullous Disease
5. Cellulitis / Impetigo
6. Eczema
7. Exanthems and Drug Eruptions
8. Hair Loss / Alopecia
9. Herpes / HPV / STDs
10. Light Diseases and Pigmentation Disorders
11. Lupus and Connective Tissue Diseases
12. Melanoma / Skin Cancer / Nevi
13. Nail Fungus and Nail Disease
14. Poison Ivy / Contact Dermatitis
15. Psoriasis and Lichen Planus
16. Scabies / Lyme Disease / Infestations
17. Seborrheic Keratoses / Benign Tumors
18. Systemic Disease
19. Tinea / Ringworm / Candidiasis
20. Urticaria / Hives
21. Vascular Tumors
22. Vasculitis
23. Warts / Molluscum / Viral Infections

---

## ⚙️ Setup & Installation

### 1. Clone / Download project
```bash
cd skin_disease_detection
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Web App

```bash
python app.py
```
Open your browser → **http://localhost:5000**

> **Demo Mode**: Without a trained model, the app runs in demo mode (simulated predictions based on image statistics). For real predictions, train the model first.

---

## 🏋️ Training the Model

### Dataset
Recommended: **DermNet** dataset from Kaggle
- URL: https://www.kaggle.com/datasets/shubhamgoel27/dermnet
- Structure: One folder per disease class

### Train
```bash
python train_model.py \
    --data_dir /path/to/dermnet/train \
    --epochs 20 \
    --batch_size 32 \
    --architecture resnet50
```

Available architectures: `resnet50` | `vgg16` | `mobilenetv2`

### Output
- `model/skin_disease_model.h5` — saved best model
- `model/class_indices.json`    — class label mapping
- `model/training_history.png`  — accuracy/loss curves
- `training_log.csv`            — epoch-by-epoch metrics

---

## 🔬 Data Augmentation (Training)

| Technique          | Value       |
|--------------------|-------------|
| Rotation           | ±20°        |
| Width/Height Shift | 20%         |
| Horizontal Flip    | Yes         |
| Zoom               | 15%         |
| Shear              | 10%         |
| Brightness         | 0.8 – 1.2× |
| Validation Split   | 20%         |

---

## 📊 Expected Performance

| Metric           | Target    |
|------------------|-----------|
| Val Accuracy     | ~75-85%   |
| Top-3 Accuracy   | ~90-95%   |
| Training Time    | ~2-4 hrs (GPU) |

*Results vary based on dataset quality and GPU availability.*

---

## 🧩 API Endpoints

| Method | Route       | Description              |
|--------|-------------|--------------------------|
| GET    | `/`         | Web UI                   |
| POST   | `/predict`  | Upload image & get results |
| GET    | `/diseases` | List all disease classes |

### POST `/predict`
**Request**: `multipart/form-data` with `file` field  
**Response**:
```json
{
  "success": true,
  "model_status": "trained",
  "predictions": [
    {
      "disease": "Eczema",
      "confidence": 87.3,
      "description": "...",
      "symptoms": ["Itching", "Dry patches"],
      "severity": "Mild to Moderate",
      "treatment": "...",
      "color": "#FFA07A"
    }
  ]
}
```

---

## 🩺 Medical Disclaimer

> This system is for **educational and research purposes only**. AI predictions are not a substitute for professional medical advice, diagnosis, or treatment. Always consult a licensed dermatologist.

---

## 🛠 Tech Stack

- **Backend**: Python, Flask
- **Deep Learning**: TensorFlow / Keras
- **Transfer Learning**: ResNet50, VGG16, MobileNetV2
- **Image Processing**: Pillow, OpenCV, NumPy
- **Frontend**: Vanilla HTML/CSS/JS
- **Visualization**: Matplotlib, Seaborn

---

*Internship Project 4 · AI/ML Track*
