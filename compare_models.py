import json
import pandas as pd
import train_logistic_regression
import train_decision_tree
import train_random_forest
import train_gradient_boosting
import train_svm

results = [
    train_logistic_regression.train(),
    train_decision_tree.train(),
    train_random_forest.train(),
    train_gradient_boosting.train(),
    train_svm.train(),
]

results_sorted = sorted(results, key=lambda x: x["accuracy"], reverse=True)

with open("model_comparison.json", "w") as f:
    json.dump(results_sorted, f, indent=2)

print("\n================ MODEL COMPARISON SUMMARY ================")
summary_df = pd.DataFrame(results_sorted)[["name", "accuracy", "f1"]]
summary_df.columns = ["Model", "Test Accuracy (%)", "Weighted F1-Score (%)"]
print(summary_df.to_string(index=False))
