import cv2
import joblib
import sys
from pathlib import Path
from skimage.feature import hog

IMAGE_SIZE = (96, 96)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "cats_dogs_svm_12orient.pkl"

def predict_image(image_path):
    model = joblib.load(MODEL_PATH)

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Unable to load image. Check the image path.")
        return

    image = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=12,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    features = features.reshape(1, -1)
    prediction = model.predict(features)[0]

    label = "CAT" if prediction == 0 else "DOG"

    print("\n========== PREDICTION RESULT ==========")
    print(f"Image: {image_path}")
    print(f"Prediction: {label}")

    if hasattr(model, "decision_function"):
        print(f"Decision score: {model.decision_function(features)[0]:.4f}")

    print("=======================================\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
    else:
        predict_image(Path(sys.argv[1]))
