# ----------------------------------
# train.py — Multi-Modal Healthcare AI
# ----------------------------------

import os
import cv2
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import (
    Input, Dense, GlobalAveragePooling2D, Concatenate
)
from tensorflow.keras.models import Model

import matplotlib.pyplot as plt

# -------------------------------
# Paths
# -------------------------------
IMAGE_DIR = "data/images"
CSV_PATH = "data/patient_data.csv"

NORMAL_DIR = os.path.join(IMAGE_DIR, "normal")
PNEU_DIR = os.path.join(IMAGE_DIR, "pneumonia")

IMG_SIZE = 224

# -------------------------------
# Load CSV (Tabular Data)
# -------------------------------
df = pd.read_csv(CSV_PATH)

# Keep only rows that have corresponding images
all_images = os.listdir(NORMAL_DIR) + os.listdir(PNEU_DIR)
df = df[df["image_name"].isin(all_images)]

# Features & labels
X_tab = df[["age", "sex", "bp", "cholesterol"]].values
y = df["disease"].values

# Scale tabular data
scaler = StandardScaler()
X_tab_scaled = scaler.fit_transform(X_tab)

# -------------------------------
# Load Images
# -------------------------------
def load_images_from_folder(folder):
    images = []
    names = []

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)

        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = preprocess_input(img)
            images.append(img)
            names.append(img_name)

    return images, names

normal_imgs, normal_names = load_images_from_folder(NORMAL_DIR)
pneu_imgs, pneu_names = load_images_from_folder(PNEU_DIR)

X_images = np.array(normal_imgs + pneu_imgs)
image_names = normal_names + pneu_names

# Reorder tabular data to match image order
df = df.set_index("image_name")
X_tab_scaled = np.array([df.loc[name][["age", "sex", "bp", "cholesterol"]] for name in image_names])
X_tab_scaled = scaler.fit_transform(X_tab_scaled)
y = np.array([df.loc[name]["disease"] for name in image_names])

print("✅ Images shape:", X_images.shape)
print("✅ Tabular shape:", X_tab_scaled.shape)
print("✅ Labels shape:", y.shape)

# -------------------------------
# Train-Test Split
# -------------------------------
X_img_train, X_img_test, X_tab_train, X_tab_test, y_train, y_test = train_test_split(
    X_images,
    X_tab_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# Multi-Modal Model
# -------------------------------

# Image branch
image_input = Input(shape=(224, 224, 3))
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_tensor=image_input
)
base_model.trainable = False

image_features = GlobalAveragePooling2D()(base_model.output)

# Tabular branch
tabular_input = Input(shape=(X_tab_train.shape[1],))
tabular_features = Dense(64, activation="relu")(tabular_input)

# Combine
combined = Concatenate()([image_features, tabular_features])
dense = Dense(128, activation="relu")(combined)
output = Dense(1, activation="sigmoid")(dense)

model = Model(
    inputs=[image_input, tabular_input],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    [X_img_train, X_tab_train],
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=([X_img_test, X_tab_test], y_test),
    verbose=1
)

print("✅ Training completed!")

# -------------------------------
# Save Model
# -------------------------------
model.save("multimodal_pneumonia_model.h5")
print("✅ Model saved as multimodal_pneumonia_model.h5")

# -------------------------------
# Evaluation
# -------------------------------
loss, acc = model.evaluate(
    [X_img_test, X_tab_test],
    y_test,
    verbose=0
)

print(f"Test Accuracy: {acc:.4f}")

# -------------------------------
# Example Prediction
# -------------------------------
sample_img = X_img_test[0].reshape(1, 224, 224, 3)
sample_tab = X_tab_test[0].reshape(1, -1)

pred = model.predict([sample_img, sample_tab])[0][0]
print("Prediction Probability:", pred)

if pred > 0.5:
    print("🫁 Pneumonia detected")
else:
    print("✅ Normal")

# -------------------------------
# Training Curves
# -------------------------------
plt.figure()
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.show()
