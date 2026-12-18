import os
import cv2
import numpy as np
import joblib

from skimage.feature import hog
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Dataset paths
DATASET_PATH = "dataset/train"
MODEL_PATH = "models"

# Image settings
IMAGE_SIZE = (96, 96)
MAX_IMAGES_PER_CLASS = 5000

X = []
y = []

print("Loading dataset...")

# Load cats and dogs
for label, animal in enumerate(["cat", "dog"]):

    count = 0

    for filename in os.listdir(DATASET_PATH):

        if filename.startswith(animal + ".") and filename.endswith(".jpg"):

            image_path = os.path.join(DATASET_PATH, filename)

            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.resize(image, IMAGE_SIZE)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            features = hog(
                image,
                orientations=12,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            X.append(features)
            y.append(label)

            count += 1

            if count >= MAX_IMAGES_PER_CLASS:
                break

    print(f"{animal}: {count} images processed")

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

print("\nFeature shape:", X.shape)

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining SVM model...")

# Tune Linear SVM
print("Tuning SVM hyperparameters...")

param_grid = {
    "C": [0.01, 0.1, 1, 10]
}

grid_search = GridSearchCV(
    LinearSVC(max_iter=10000, random_state=42),
    param_grid,
    cv=2,
    scoring="accuracy",
    n_jobs=1,
    verbose=1
)

grid_search.fit(X_train, y_train)

model = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_)

# Predictions
y_pred = model.predict(X_val)

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save model
os.makedirs(MODEL_PATH, exist_ok=True)

joblib.dump(model, os.path.join(MODEL_PATH, "cats_dogs_svm.pkl"))

print("\nModel saved successfully!")







