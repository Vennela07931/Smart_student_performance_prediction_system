import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["Attendance", "Assignments", "Previous_Scores"]

def load_data():
    df = pd.read_csv("StudentPerformanceFactors.csv")
    required_raw = ["Attendance", "Previous_Scores", "Hours_Studied", "Tutoring_Sessions", "Exam_Score"]
    df = df[required_raw].dropna()

    df = df[(df["Attendance"] >= 0) & (df["Attendance"] <= 100)]
    df = df[(df["Previous_Scores"] >= 0) & (df["Previous_Scores"] <= 100)]
    df = df[(df["Exam_Score"] >= 0) & (df["Exam_Score"] <= 100)]

    df["Assignments"] = np.clip(
        50.0 + df["Tutoring_Sessions"] * 6.0 + (df["Hours_Studied"] - 15.0) * 1.2,
        0.0,
        100.0,
    ).round(1)

    def categorize_risk(score):
        if score >= 70:
            return "Low Risk"
        elif score >= 60:
            return "Medium Risk"
        else:
            return "High Risk"

    df["Risk_Level"] = df["Exam_Score"].apply(categorize_risk)

    X = df[FEATURES]
    y = df["Risk_Level"]

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
