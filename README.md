# Skin Cancer Classification Using Deep Learning

## Project Overview
A deep learning-based Skin Cancer Classification system that analyzes uploaded skin lesion images and predicts potential skin cancer categories using a Convolutional Neural Network (CNN).

## Technologies Used
- Python
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- OpenCV
- HTML
- Flask (only if used in the application)

## Project Features
- Upload skin lesion images.
- Preprocess images before prediction.
- Analyze images using a trained CNN model.
- Display the predicted skin lesion category.

## Project Structure
- `Dataset/` – Dataset used for training and testing.
- `RawDataset/` – Original skin lesion images.
- `Trained_Models/` – Model files (stored locally if too large for GitHub).
- `app.py` – Main application.
- `train_cnn.ipynb` – CNN training notebook.
- `train_cnn.html` – Training notebook export.

## How to Run
1. Clone this repository.
2. Install the required Python packages.
3. Ensure the trained model is available locally.
4. Run the application using:

```bash
python app.py
```

## Disclaimer
This project is developed for academic and educational purposes. Its predictions are not a medical diagnosis and should not replace professional medical evaluation.
