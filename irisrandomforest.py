import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns




def main():
# Load Iris dataset
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target
target_names = iris.target_names


# Quick EDA: class distribution
df = pd.concat([X, pd.Series(y, name='target')], axis=1)
print("Class counts:\n", df['target'].value_counts().sort_index())


# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, stratify=y, random_state=42
)


# Preprocessing: scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Model: RandomForest
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_scaled, y_train)


# Evaluation
y_pred = clf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc:.4f}")
print("Classification report:\n", classification_report(y_test, y_pred, target_names=target_names))


# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Iris (RandomForest)')
plt.tight_layout()
plt.savefig('confusion_matrix_iris.png')
print('Saved confusion_matrix_iris.png')


# Save model and scaler
joblib.dump(clf, 'iris_rf_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
print('Saved model -> iris_rf_model.joblib and scaler -> scaler.joblib')




if __name__ == '__main__':
main()
