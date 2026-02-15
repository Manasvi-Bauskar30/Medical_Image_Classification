# Medical Image Classification 

## Project Title

**Pneumonia Detection from Chest X-ray using Deep Learning (CNN)**

This project is a Deep Learning based web application that detects Pneumonia from chest X-ray images.
Users can upload an X-ray image through a web interface and the system predicts whether lungs are **NORMAL** or **PNEUMONIA INFECTED**.

---

## Folder Structure

```
Medical_Image_Classification
│
├── dataset/                # Chest X-ray dataset
├── models/                 # Saved trained model (.h5)
├── static/
│     └── uploads/          # Uploaded images stored here
├── templates/
│     ├── index.html        # Upload page
│     └── result.html       # Prediction result page
├── src/
│     ├── train.py          # Model training script
│     └── predict.py        # Terminal prediction script
├── app.py                  # Flask web application
└── README.md
```

---

## System Requirements

* Python 3.10 or 3.11 (Recommended)
* RAM: Minimum 8 GB
* OS: Windows / Linux / Mac
* Internet (only for dataset download)

---

## Required Libraries

Install all dependencies before running the project.

```
pip install tensorflow
pip install flask
pip install numpy
pip install matplotlib
pip install pillow
pip install scikit-learn
```

---

## Dataset Setup

Download dataset from Kaggle:

Chest X-Ray Pneumonia Dataset

After downloading, extract and place it inside the `dataset` folder:

```
dataset/chest_xray/
    train/
    test/
    val/
```

---

## Step 1 – Train the Model

Go to src directory:

```
cd src
python train.py
```

Training will take 15–40 minutes depending on system performance.

After successful training:

```
models/pneumonia_model.h5
```

will be created automatically.

---

## Step 2 – Test Prediction (Terminal)

You can test prediction without the website.

```
cd src
python predict.py
```

Enter image path example:

```
../dataset/chest_xray/test/NORMAL/NORMAL2-IM-1427-0001.jpeg
```

Output:

```
Prediction: NORMAL
```

---

## Step 3 – Run Web Application

Go to main directory:

```
cd ..
python app.py
```

Open browser:

```
http://127.0.0.1:5000
```

---

## How to Use the Website

1. Open the webpage
2. Click **Choose File**
3. Upload a chest X-ray image
4. Click **Predict**
5. View result (Normal / Pneumonia)

---

## Model Details

* Algorithm: Convolutional Neural Network (CNN)
* Image Size: 150 × 150
* Activation Function: ReLU
* Output Activation: Sigmoid
* Loss Function: Binary Crossentropy
* Optimizer: Adam

---

## Troubleshooting

### Model file not found

Make sure:

```
models/pneumonia_model.h5
```

exists.

### TensorFlow error

Use Python 3.10 (TensorFlow may not work with latest Python versions).

### Website not opening

Ensure Flask server is running and open:

```
http://127.0.0.1:5000
```

---

## Future Scope

* Detect multiple lung diseases
* Cloud deployment
* Mobile application
* Real hospital integration

---

## Author

Manasvi Bauskar
