import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib




def load_wine_data():
# Try seaborn dataset if available
try:
df = sns.load_dataset('wine')
except:
# Fallback: generate synthetic wine-like dataset
from sklearn.datasets import load_wine
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
return df




def main():
df = load_wine_data()
print("Dataset shape:", df.shape)


# Features and target
if 'target' in df.columns:
X = df.drop('target', axis=1)
y = df['target']
else:
# For seaborn dataset fallback
X = df.drop('quality', axis=1)
y = df['quality'] > df['quality'].median() # Binary classification


# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, stratify=y, random_state=42
)


# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Model: Gradient Boosting
clf = GradientBoostingClassifier(random_state=42)
clf.fit(X_train_scaled, y_train)


# Evaluation
y_pred = clf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc:.4f}")
print("Classification report:\n", classification_report(y_test, y_pred))


# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Wine Quality (Gradient Boosting)')
plt.tight_layout()
plt.savefig('confusion_matrix_wine.png')
print('Saved confusion_matrix_wine.png')


# Save model and scaler
joblib.dump(clf, 'wine_gb_model.joblib')
joblib.dump(scaler, 'wine_scaler.joblib')
print('Saved model -> wine_gb_model.joblib and scaler -> wine_scaler.joblib')




if __name__ == '__main__':
main()
