import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from data_utils import load_data

def train():
    X_train, X_test, y_train, y_test = load_data()
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)

    joblib.dump(model, "models/gradient_boosting.pkl")
    print(f"=== Gradient Boosting ===\nAccuracy: {acc}% | Weighted F1: {f1}%")
    print(classification_report(y_test, y_pred))
    return {"name": "Gradient Boosting", "key": "gradient_boosting", "accuracy": acc, "f1": f1}

if __name__ == "__main__":
    train()
