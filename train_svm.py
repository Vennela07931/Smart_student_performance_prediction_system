import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from data_utils import load_data

def train():
    X_train, X_test, y_train, y_test = load_data()
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)

    joblib.dump(model, "models/svm.pkl")
    print(f"=== Support Vector Machine (SVM) ===\nAccuracy: {acc}% | Weighted F1: {f1}%")
    print(classification_report(y_test, y_pred))
    return {"name": "SVM (RBF Kernel)", "key": "svm", "accuracy": acc, "f1": f1}

if __name__ == "__main__":
    train()
