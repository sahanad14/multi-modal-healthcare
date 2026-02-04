import os
import pandas as pd
import random

# Paths to image folders
normal_dir = "data/images/normal"
pneumonia_dir = "data/images/pneumonia"

rows = []

# NORMAL images → label 0
for img in os.listdir(normal_dir):
    rows.append([
        img,
        random.randint(20, 60),     # age
        random.randint(0, 1),       # sex
        random.randint(110, 140),   # bp
        random.randint(170, 220),   # cholesterol
        0                            # disease
    ])

# PNEUMONIA images → label 1
for img in os.listdir(pneumonia_dir):
    rows.append([
        img,
        random.randint(30, 80),     # age
        random.randint(0, 1),       # sex
        random.randint(120, 160),   # bp
        random.randint(180, 250),   # cholesterol
        1                            # disease
    ])

# Create DataFrame
df = pd.DataFrame(
    rows,
    columns=["image_name", "age", "sex", "bp", "cholesterol", "disease"]
)

# Save CSV
os.makedirs("data", exist_ok=True)
df.to_csv("data/patient_data.csv", index=False)

print("✅ patient_data.csv created successfully!")
