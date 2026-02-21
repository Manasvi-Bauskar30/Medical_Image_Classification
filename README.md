# 🧠 Medical Image Classification – Pneumonia Detection (CNN)

## 📌 Project Overview

This project is a Deep Learning based medical diagnosis system that detects **Pneumonia from Chest X-ray images** using a Convolutional Neural Network (CNN).

The application allows users (or doctors) to upload an X-ray image through a web interface, and the trained model predicts whether the lungs are **NORMAL** or **PNEUMONIA INFECTED**.

This project follows a complete **Data Science pipeline**:
EDA → Data Preprocessing → Model Training → Evaluation → Deployment (Flask Web App)

---

## 🎯 Problem Statement

Manual examination of chest X-rays is time-consuming and depends heavily on radiologist expertise.
The goal of this project is to build an AI-based system that assists in **early detection of Pneumonia** using medical images.

---

## 🧪 Exploratory Data Analysis (EDA)

Before training the model, exploratory data analysis was performed using a Jupyter Notebook.

EDA tasks performed:

* Checked class distribution (Normal vs Pneumonia)
* Visual inspection of sample X-ray images
* Image dimension analysis
* Pixel intensity distribution analysis
* Detection of corrupted/unreadable images

EDA Notebook:

```
notebooks/eda.ipynb
```

This step ensured dataset quality and helped decide preprocessing and normalization strategy.

---

## 🗂️ Updated Folder Structure

```
Medical_Image_Classification
│
├── dataset/
│     └── chest_xray/
│           ├── train/
│           ├── test/
│           └── val/
│
├── notebooks/
│     └── eda.ipynb              # Exploratory Data Analysis
│
├── models/
│     └── pneumonia_model.h5     # Trained CNN model
│
├── static/
│     └── uploads/               # Uploaded images
│
├── templates/
│     ├── index.html             # Upload page
│     └── result.html            # Prediction page
│
├── src/
│     ├── train.py               # Model training
│     └── predict.py             # Terminal prediction
│
├── app.py                       # Flask web application
├── requirements.txt             # Dependencies
└── README.md
```

---

## ⚙️ System Requirements

* Python 3.10 (Recommended)
* RAM: 8 GB minimum
* OS: Windows / Linux / Mac

---

## 📦 Required Libraries

Install dependencies:

```
pip install -r requirements.txt
```

(Or manually install: tensorflow, flask, numpy, matplotlib, pillow, opencv-python, scikit-learn)

---

## 📊 Dataset

Dataset used: **Chest X-Ray Pneumonia Dataset (Kaggle)**

After download, place dataset as:

```
dataset/chest_xray/
    train/
    test/
    val/
```

---

## 🚀 Step 1 – Train the CNN Model

```
cd src
python train.py
```

After training completes, the model will be saved:

```
models/pneumonia_model.h5
```

---

## 🔍 Step 2 – Test Prediction via Terminal

```
cd src
python predict.py
```

Example input:

```
../dataset/chest_xray/test/NORMAL/NORMAL2-IM-1427-0001.jpeg
```

Output:

```
Prediction: NORMAL
```

---

## 🌐 Step 3 – Run Web Application

From project root directory:

```
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

Upload an X-ray → Click Predict → View Result.

---

## 🧠 Model Details

* Model Type: Convolutional Neural Network (CNN)
* Image Size: 150×150
* Activation Function: ReLU
* Output Layer: Sigmoid
* Loss Function: Binary Crossentropy
* Optimizer: Adam

---

## 🔄 Workflow

1. Data Collection (Medical X-ray images)
2. Exploratory Data Analysis (Notebook)
3. Image Preprocessing & Normalization
4. CNN Model Training
5. Model Evaluation
6. Prediction System
7. Flask Web Deployment

---

## 📈 Future Improvements

* Multi-disease detection (COVID-19, Tuberculosis)
* Model performance optimization
* Cloud deployment (AWS/Render)
* Mobile application integration

---

## 👤 Author

**Manasvi Bauskar**
