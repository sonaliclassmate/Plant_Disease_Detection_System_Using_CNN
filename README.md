
# Plant Disease Detection System Using CNN

Automated plant disease detection solution using Convolutional Neural Networks (CNN) and EfficientNet to identify plant diseases from leaf images.

## About
This project aims to help farmers and agricultural researchers detect plant diseases early using deep learning. The system classifies leaf images into healthy or diseased categories using a trained CNN model.

## Features
- CNN-based image classification
- EfficientNet architecture
- Pre-trained model included
- Jupyter notebooks for training
- Easy testing with sample images

## Dataset
Uses the **New Plant Diseases Dataset (Augmented)** containing healthy and diseased plant leaf images.

## Project Structure
```
Plant_Disease_Detection_System_Using_CNN/
├── New Plant Diseases Dataset(Augmented)/
├── test/
├── app_new.py
├── plant_disease_detection_final_train.ipynb
├── plant_disease_detetion_train.ipynb
├── test_tensorflow.py
├── trained_efficientnet_modelJN.h5
└── README.md
```

## Installation
```bash
git clone https://github.com/sonaliclassmate/Plant_Disease_Detection_System_Using_CNN.git
cd Plant_Disease_Detection_System_Using_CNN
pip install tensorflow numpy opencv-python efficientnet
```

## Usage
```bash
python test_tensorflow.py
```

## Model Training
Use the Jupyter notebooks to train or retrain the model with the dataset.

## Future Improvements
- Web or mobile application
- Real-time camera detection
- Model optimization for deployment

