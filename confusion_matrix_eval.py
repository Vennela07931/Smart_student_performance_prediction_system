import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from data_utils import load_data

X_train, X_test, y_train, y_test = load_data()

model_keys = [
    ("Random Forest", "models/random_forest.pkl"),
    ("Gradient Boosting", "models/gradient_boosting.pkl"),
    ("Decision Tree", "models/decision_tree.pkl"),
    ("SVM (RBF Kernel)", "models/svm.pkl"),
    ("Logistic Regression", "models/logistic_regression.pkl"),
]

labels = ["Low Risk", "Medium Risk", "High Risk"]

for name, path in model_keys:
    clf = joblib.load(path)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print(f"\n==================== {name} ====================")
    print(f"Accuracy: {acc:.2f}%")
    print("Confusion Matrix (Rows = Actual, Columns = Predicted):")
    print(f"Labels: {labels}")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

    plt.figure(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix — {name} (Acc: {acc:.2f}%)")
    plt.xlabel("Predicted Risk Level")
    plt.ylabel("Actual Risk Level")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f"cm_{safe_name}.png", dpi=150)
    plt.close()

print("\nSaved confusion matrix images (cm_*.png) in project folder.")
