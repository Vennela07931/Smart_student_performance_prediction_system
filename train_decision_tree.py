import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from data_utils import load_data

def train():
    X_train, X_test, y_train, y_test = load_data()
    model = DecisionTreeClassifier(max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1 = round(f1_score(y_test, y_pred, average="weighted") * 100, 2)

    joblib.dump(model, "models/decision_tree.pkl")
    print(f"=== Decision Tree ===\nAccuracy: {acc}% | Weighted F1: {f1}%")
    print(classification_report(y_test, y_pred))
    return {"name": "Decision Tree", "key": "decision_tree", "accuracy": acc, "f1": f1}

if __name__ == "__main__":
    train()
