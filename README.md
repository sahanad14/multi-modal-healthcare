# 🫁 Multi-Modal Healthcare AI: Pneumonia Detection

## 📌 Project Overview

This project implements a **Multi-Modal Deep Learning system** to detect **Pneumonia** by combining:

* **Chest X-ray images** (image modality)
* **Patient clinical data** (tabular modality: age, sex, blood pressure, cholesterol)

By fusing visual features from medical images with structured patient data, the model achieves **higher diagnostic accuracy** compared to single‑modality approaches.

---

## 🎯 Objective

To build an end‑to‑end AI system that:

* Learns visual patterns from chest X‑ray images using CNNs
* Learns patient health patterns from tabular data
* Combines both modalities for robust pneumonia prediction

---

## 🧠 Model Architecture

### 🔹 Image Branch

* Pretrained **ResNet50** (ImageNet weights)
* Feature extraction using **Global Average Pooling**
* Frozen base model for transfer learning

### 🔹 Tabular Branch

* Input features: `age`, `sex`, `bp`, `cholesterol`
* Standardized using **StandardScaler**
* Dense neural network layer (ReLU)

### 🔹 Fusion Layer

* Concatenation of image and tabular features
* Fully connected layers for final classification
* Sigmoid output for binary prediction (Normal / Pneumonia)

---

## 🗂️ Project Structure

```
multi_modal_healthcare/
│
├── data/
│   ├── images/
│   │   ├── normal/
│   │   └── pneumonia/
│   └── patient_data.csv
│
├── train.py
├── create_csv.py
├── multimodal_pneumonia_model.keras
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

* **Python 3.9+**
* **TensorFlow / Keras** – Deep Learning
* **OpenCV** – Image processing
* **Pandas & NumPy** – Data handling
* **Scikit‑learn** – Scaling & splitting
* **Matplotlib** – Training visualization

---

## 📊 Dataset Details

### 🔸 Image Data

* Chest X‑ray images
* Two classes:

  * `normal`
  * `pneumonia`

### 🔸 Tabular Data (`patient_data.csv`)

| Feature     | Description       |
| ----------- | ----------------- |
| age         | Patient age       |
| sex         | Gender (0 / 1)    |
| bp          | Blood pressure    |
| cholesterol | Cholesterol level |
| disease     | Target label      |

---

## 🚀 How to Run the Project

### 1️⃣ Create Conda Environment

```bash
conda create -n multi_modal python=3.9
conda activate multi_modal
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Train the Model

```bash
python train.py
```

---

## ✅ Output

* Training & validation accuracy ~**95%**
* Saved trained model:

  ```
  multimodal_pneumonia_model.keras
  ```
* Sample prediction output:

```
Prediction probability: 0.99
🫁 Pneumonia detected
```

---

## 📈 Results

* Successfully combines multi‑source medical data
* Improves robustness over image‑only models
* Demonstrates real‑world healthcare AI application

---

## 🧪 Future Enhancements

* Deploy using **Streamlit / Flask**
* Add explainability (Grad‑CAM)
* Fine‑tune ResNet layers
* Extend to multi‑disease classification

---

## 🧑‍💻 Author

**Sahana**
Data Science & AI Enthusiast

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and feel free to fork or extend it!
