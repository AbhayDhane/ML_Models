
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Dataset: Pima Indians Diabetes dataset from UCI via seaborn or sklearn (we will use seaborn load_dataset for simplicity)
try:
    import seaborn as sns
    df = sns.load_dataset('diabetes')
except:
    # If seaborn doesn’t provide, fallback to sklearn.datasets
    from sklearn.datasets import load_diabetes
    data = load_diabetes()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target


def main():
    print("Dataset shape:", df.shape)

    # Features and target
    if 'target' in df.columns:
        X = df.drop('target', axis=1)
        y = (df['target'] > df['target'].median()).astype(int)  # Binary classification
    else:
        # If using seaborn diabetes dataset (binary)
        X = df.drop('diabetes', axis=1)
        y = df['diabetes']

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model: SVM
    clf = SVC(kernel='rbf', probability=True, random_state=42)
    clf.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print("Classification report:\n", classification_report(y_test, y_pred))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Diabetes (SVM)')
    plt.tight_layout()
    plt.savefig('confusion_matrix_diabetes.png')
    print('Saved confusion_matrix_diabetes.png')

    # Save model and scaler
    joblib.dump(clf, 'diabetes_svm_model.joblib')
    joblib.dump(scaler, 'diabetes_scaler.joblib')
    print('Saved model -> diabetes_svm_model.joblib and scaler -> diabetes_scaler.joblib')


if __name__ == '__main__':
    main()

# --- end of file ---
