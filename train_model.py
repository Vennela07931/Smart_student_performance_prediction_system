import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

df = pd.read_csv("StudentPerformanceFactors.csv")

required_raw = ["Attendance", "Previous_Scores", "Hours_Studied", "Tutoring_Sessions", "Exam_Score"]
df = df[required_raw].dropna()

df = df[(df["Attendance"] >= 0) & (df["Attendance"] <= 100)]
df = df[(df["Previous_Scores"] >= 0) & (df["Previous_Scores"] <= 100)]
df = df[(df["Exam_Score"] >= 0) & (df["Exam_Score"] <= 100)]

# Derive an Assignments score (0-100) from tutoring sessions and study hours
df["Assignments"] = np.clip(
    50.0 + df["Tutoring_Sessions"] * 6.0 + (df["Hours_Studied"] - 15.0) * 1.2,
    0.0,
    100.0,
).round(1)

features = ["Attendance", "Assignments", "Previous_Scores"]

def categorize_risk(score):
    if score >= 70:
        return "Low Risk"
    elif score >= 60:
        return "Medium Risk"
    else:
        return "High Risk"

df["Risk_Level"] = df["Exam_Score"].apply(categorize_risk)

X = df[features]
y = df["Risk_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Model Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, "student_risk_model.pkl")

importances = {
    feat: round(float(imp) * 100, 2)
    for feat, imp in zip(features, model.feature_importances_)
}
with open("feature_importance.json", "w") as f:
    json.dump(importances, f)

print("Saved student_risk_model.pkl and feature_importance.json")
