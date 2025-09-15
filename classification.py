"""
ml_iris_classification.py
Simple end-to-end ML example: train RandomForest on Iris, evaluate, save model.
Run: python ml_daily_001_iris_classification.py
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import argparse
import json

# ---------- Settings ----------
RANDOM_STATE = 42
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "iris_rf.joblib"

# ---------- Helpers ----------
def load_data():
    iris = datasets.load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    feature_names = X.columns.tolist()
    target_names = iris.target_names.tolist()
    return X, y, feature_names, target_names

def train_and_evaluate(test_size=0.2):
    X, y, feat_names, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=target_names, output_dict=True)
    cm = confusion_matrix(y_test, preds)

    # Save model and metadata
    joblib.dump({
        "model": clf,
        "feature_names": feat_names,
        "target_names": target_names,
        "random_state": RANDOM_STATE,
    }, MODEL_PATH)

    results = {
        "accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }
    return results

def predict_from_cli(sepal_length, sepal_width, petal_length, petal_width):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Train first by running the script without --predict.")

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    targets = saved["target_names"]

    x = np.array([sepal_length, sepal_width, petal_length, petal_width]).reshape(1, -1)
    pred_idx = int(model.predict(x)[0])
    proba = model.predict_proba(x)[0].tolist()
    return {"prediction": targets[pred_idx], "probabilities": proba}

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Train / predict Iris RandomForest example")
    parser.add_argument("--train", action="store_true", help="Train model and save it")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set fraction for evaluation")
    parser.add_argument("--predict", action="store_true", help="Run a single prediction from CLI args")
    parser.add_argument("--sepal-length", type=float, default=5.1)
    parser.add_argument("--sepal-width", type=float, default=3.5)
    parser.add_argument("--petal-length", type=float, default=1.4)
    parser.add_argument("--petal-width", type=float, default=0.2)
    args = parser.parse_args()

    if args.train:
        print("Training model...")
        results = train_and_evaluate(test_size=args.test_size)
        print("\n=== Results ===")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print("Confusion matrix:")
        print(pd.DataFrame(results["confusion_matrix"]))
        print("\nClassification report (summary):")
        # pretty print small summary
        for k, v in results["classification_report"].items():
            if k.isdigit() or k in ['0','1','2']:
                continue
        # dump to json file for record
        with open("training_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("Model saved to:", MODEL_PATH)
        print("Training results saved to training_results.json")
        return

    if args.predict:
        out = predict_from_cli(args.sepal_length, args.sepal_width, args.petal_length, args.petal_width)
        print("Input features:", [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width])
        print("Prediction:", out["prediction"])
        print("Probabilities:", out["probabilities"])
        return

    # default behaviour: train then run a sample predict
    print("No flags provided. Running full train -> evaluate -> sample predict.")
    results = train_and_evaluate(test_size=args.test_size)
    print("\nAccuracy:", results["accuracy"])
    print("Saved model at", MODEL_PATH)
    print("\nExample prediction for [5.9, 3.0, 5.1, 1.8]:")
    print(predict_from_cli(5.9, 3.0, 5.1, 1.8))

if __name__ == "__main__":
    main()
