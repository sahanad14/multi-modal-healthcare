# 🏥 Multi-Modal Healthcare AI: Pneumonia Detection

## 📌 Project Overview

This project is an **end-to-end Multi-Modal Deep Learning system** that detects **Pneumonia** by combining:

* 🫁 **Chest X-ray images** (CNN-based feature extraction)
* 📊 **Patient clinical/tabular data** (age, vitals, symptoms, etc.)

The model fuses both modalities to make a **single, robust medical prediction**, closely mimicking real-world clinical decision-making.

---

## 🚀 Key Highlights

* ✅ Multi-modal learning (Image + Tabular data)
* ✅ Pretrained **ResNet50** for medical image feature extraction
* ✅ TensorFlow / Keras Functional API
* ✅ Binary classification (Normal vs Pneumonia)
* ✅ High validation accuracy (~95%)
* ✅ End-to-end pipeline: training → evaluation → prediction

---

## 🧠 Model Architecture

### 🔹 Image Branch

* Input: Chest X-ray images (224 × 224 × 3)
* Backbone: **ResNet50 (pretrained on ImageNet)**
* Feature extraction using Global Average Pooling

### 🔹 Tabular Branch

* Input: 4 numerical clinical features
* Dense layer for feature embedding

### 🔹 Fusion Layer

* Concatenation of image + tabular features
* Fully connected layers
* Sigmoid output for binary classification

---

## 📂 Project Structure

```
multi_modal_healthcare/
│
├── data/
│   ├── images/
│   │   ├── normal/
│   │   └── pneumonia/
│   └── tabular_data.csv
│
├── train.py              # Model training script
├── predict.py            # Single prediction script
├── requirements.txt      # Dependencies
├── README.md             # Project documentation
└── multimodal_pneumonia_model.h5  # Trained model (optional)
```

---

## ⚙️ Installation & Setup

### 1️⃣ Create Conda Environment

```bash
conda create -n multi_modal python=3.9
conda activate multi_modal
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Model Training

Run the training script:

```bash
python train.py
```

During training, you will see:

* Dataset shapes
* Model summary
* Epoch-wise accuracy and loss

---

## 🔍 Prediction Example

```bash
python predict.py
```

### Sample Output:

```
Prediction probability: 0.9976889
🫁 Pneumonia detected
```

---

## 📊 Results

* **Validation Accuracy:** ~95%
* **Loss:** Low and stable
* Demonstrates strong performance using multi-modal fusion

---

## ⚠️ Note on Model File

The trained model file (`.h5`) is large (>50MB). In real-world projects, it is recommended to:

* Use **Git LFS**, or
* Exclude model files using `.gitignore`

---

## 💡 Real-World Applications

* AI-assisted radiology systems
* Clinical decision support tools
* Healthcare diagnostics platforms
* Medical AI research and education

---

## 🧪 Tech Stack

* Python
* TensorFlow / Keras
* NumPy, Pandas
* OpenCV / PIL
* Scikit-learn

---

## 👩‍💻 Author

**Sahana D**
Aspiring Data Scientist | Machine Learning & AI Enthusiast

🔗 GitHub: [https://github.com/sahanad14](https://github.com/sahanad14)

---

⭐ If you like this project, don’t forget to star the repository!
