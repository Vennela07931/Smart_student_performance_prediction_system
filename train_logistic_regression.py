import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from data_utils import load_data

def train():
    X_train, X_test, y_train, y_test = load_data()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)

    joblib.dump(model, "models/logistic_regression.pkl")
    print(f"=== Logistic Regression ===\nAccuracy: {acc}% | Weighted F1: {f1}%")
    print(classification_report(y_test, y_pred))
    return {"name": "Logistic Regression", "key": "logistic_regression", "accuracy": acc, "f1": f1}

if __name__ == "__main__":
    train()
