# Cats vs Dogs Image Classification

Machine Learning project for classifying cat and dog images using HOG feature extraction and Linear SVM.

## Technologies
- Python
- OpenCV
- Scikit-learn
- Scikit-image
- NumPy
- Streamlit
- Pillow
- Joblib

## Machine Learning Workflow
1. Image preprocessing
2. Image resizing (96x96)
3. Grayscale conversion
4. HOG feature extraction
5. Linear SVM training
6. GridSearchCV hyperparameter tuning
7. Model evaluation
8. Image prediction

## Model Configuration
- Algorithm: Linear SVM
- HOG Orientations: 12
- Best C: 0.01
- Training Images: 10,000
- Validation Images: 2,000

## Performance
- Validation Accuracy: 71.75%
- Cross-validation Accuracy: 72.4375%

## Run Application

Install dependencies:

pip install -r requirements.txt

Start Streamlit:

streamlit run app.py

## Dataset
Kaggle Dogs vs Cats dataset. Dataset files are excluded from this repository.

## Internship
Prodigy InfoTech Machine Learning Internship - Task 03.
