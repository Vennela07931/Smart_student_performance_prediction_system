import matplotlib.pyplot as plt
import matplotlib.patches as patches

total = 6607
train = round(total * 0.8)
test = total - train

fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=200)
fig.patch.set_facecolor("#0b0f17")
ax.set_facecolor("#0b0f17")
ax.set_xlim(0, 115)
ax.set_ylim(0, 62)
ax.axis("off")

ax.text(3.5, 58.5, "Train–Test Data Split Diagram (StudentPerformanceFactors.csv)",
        color="#f8fafc", fontsize=14.5, fontweight="bold", ha="left", va="center")
ax.text(3.5, 55.2, "Stratified 0.8 / 0.2 Split in data_utils.py (train_test_split, test_size=0.2, random_state=42, stratify=y)",
        color="#94a3b8", fontsize=9.8, ha="left", va="center")

src = patches.FancyBboxPatch(
    (27.5, 41.5), 60, 10.5,
    boxstyle="round,pad=0.3,rounding_size=1.2",
    linewidth=1.5, edgecolor="#3b82f6", facecolor="#0f1926"
)
ax.add_patch(src)
ax.text(57.5, 48.6, "Full Dataset: StudentPerformanceFactors.csv",
        color="#f8fafc", fontsize=11, fontweight="bold", ha="center", va="center")
ax.text(57.5, 44.5, f"{total:,} Total Student Records   •   3 Features: Attendance, Assignments, Previous_Scores",
        color="#cbd5e1", fontsize=9, ha="center", va="center")

arr = dict(arrowstyle="->", color="#94a3b8", lw=1.7, mutation_scale=13)
ax.annotate("", xy=(31.5, 34.8), xytext=(48.0, 41.1), arrowprops=arr)
ax.annotate("", xy=(83.5, 34.8), xytext=(67.0, 41.1), arrowprops=arr)

tr_box = patches.FancyBboxPatch(
    (6.0, 13.5), 51.0, 20.8,
    boxstyle="round,pad=0.3,rounding_size=1.2",
    linewidth=1.5, edgecolor="#22c55e", facecolor="#0d2118"
)
ax.add_patch(tr_box)
ax.text(31.5, 31.2, "Training Set (0.8 Split)",
        color="#4ade80", fontsize=11.5, fontweight="bold", ha="center", va="center")
ax.text(31.5, 27.0, f"{train:,} Records",
        color="#f8fafc", fontsize=15, fontweight="bold", ha="center", va="center")
ax.text(31.5, 22.3, "• Used to fit all 5 ML models in train_*.py", color="#cbd5e1", fontsize=8.8, ha="center", va="center")
ax.text(31.5, 19.3, "• Stratified across Low, Medium & High Risk", color="#cbd5e1", fontsize=8.8, ha="center", va="center")
ax.text(31.5, 16.3, "• Random Forest, GradBoost, DT, SVM, LogReg", color="#cbd5e1", fontsize=8.8, ha="center", va="center")

te_box = patches.FancyBboxPatch(
    (58.0, 13.5), 51.0, 20.8,
    boxstyle="round,pad=0.3,rounding_size=1.2",
    linewidth=1.5, edgecolor="#f59e0b", facecolor="#21180b"
)
ax.add_patch(te_box)
ax.text(83.5, 31.2, "Testing Set (0.2 Split)",
        color="#facc15", fontsize=11.5, fontweight="bold", ha="center", va="center")
ax.text(83.5, 27.0, f"{test:,} Records",
        color="#f8fafc", fontsize=15, fontweight="bold", ha="center", va="center")
ax.text(83.5, 22.3, "• Held-out unseen records for evaluation", color="#cbd5e1", fontsize=8.8, ha="center", va="center")
ax.text(83.5, 19.3, "• Computes accuracy, F1 & confusion matrix", color="#cbd5e1", fontsize=8.8, ha="center", va="center")
ax.text(83.5, 16.3, "• Saves comparison to model_comparison.json", color="#cbd5e1", fontsize=8.8, ha="center", va="center")

bar_x, bar_y, bar_w, bar_h = 6.0, 4.5, 103.0, 5.5
train_w = bar_w * (train / total)
test_w = bar_w * (test / total)

ax.add_patch(patches.Rectangle((bar_x, bar_y), train_w, bar_h, facecolor="#16a34a", edgecolor="#0b0f17", lw=1.2))
ax.add_patch(patches.Rectangle((bar_x + train_w, bar_y), test_w, bar_h, facecolor="#d97706", edgecolor="#0b0f17", lw=1.2))

ax.text(bar_x + train_w / 2, bar_y + bar_h / 2, f"Train: {train:,} records (0.8)",
        color="#ffffff", fontsize=9.2, fontweight="bold", ha="center", va="center")
ax.text(bar_x + train_w + test_w / 2, bar_y + bar_h / 2, f"Test: {test:,} (0.2)",
        color="#ffffff", fontsize=9.2, fontweight="bold", ha="center", va="center")

plt.tight_layout(pad=0.2)
plt.savefig("train_test_split_diagram.png", dpi=200, facecolor="#0b0f17")
