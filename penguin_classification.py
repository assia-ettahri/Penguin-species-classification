# -*- coding: utf-8 -*-
"""
Penguin Species Classification
--------------------------------
Predicts penguin species (Adelie, Chinstrap, Gentoo) from physical
measurements (bill length/depth, flipper length, body mass, etc.)
using and comparing several classic ML classifiers.

Author: Assia Ettahri
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

sns.set(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

# -------------------------------------------------------------------
# 1. Load data
# -------------------------------------------------------------------
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
df = pd.read_csv(DATA_URL)
print(df.head())

# -------------------------------------------------------------------
# 2. Exploratory Data Analysis
# -------------------------------------------------------------------
print("\n=== Dataset info ===")
df.info()

print("\n=== Missing values ===")
print(df.isnull().sum())

print("\n=== Species distribution ===")
print(df["species"].value_counts())

df.hist(figsize=(10, 8))
plt.tight_layout()
plt.savefig("outputs/feature_distributions.png", dpi=150)
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.show()

# -------------------------------------------------------------------
# 3. Preprocessing
# -------------------------------------------------------------------
df = df.dropna()

le_island = LabelEncoder()
le_sex = LabelEncoder()
df["island"] = le_island.fit_transform(df["island"])
df["sex"] = le_sex.fit_transform(df["sex"])

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")

# -------------------------------------------------------------------
# 4. Train & evaluate multiple models
# -------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", random_state=42),
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted"),
        "Recall": recall_score(y_test, y_pred, average="weighted"),
        "F1-Score": f1_score(y_test, y_pred, average="weighted"),
    }

    print(f"\n{name} — Accuracy: {results[name]['Accuracy']:.4f}")
    print(classification_report(y_test, y_pred))

# -------------------------------------------------------------------
# 5. Model comparison table
# -------------------------------------------------------------------
summary_df = pd.DataFrame(results).T.round(4)
summary_df.index.name = "Model"
summary_df = summary_df.reset_index()
print("\n=== Model comparison ===")
print(summary_df.to_string(index=False))

# -------------------------------------------------------------------
# 6. Model comparison chart
# -------------------------------------------------------------------
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
x = np.arange(len(metrics))
width = 0.15
colors = ["steelblue", "seagreen", "tomato", "goldenrod", "purple"]

fig, ax = plt.subplots(figsize=(11, 6))
for i, (name, scores) in enumerate(results.items()):
    vals = [scores[m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=name, color=colors[i], alpha=0.85)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=7,
        )

ax.set_xticks(x + width * 2)
ax.set_xticklabels(metrics)
ax.set_ylim(0.8, 1.05)
ax.set_ylabel("Score")
ax.set_title("Model Comparison — Penguin Species Classification")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.show()

# -------------------------------------------------------------------
# 7. Confusion matrices
# -------------------------------------------------------------------
species_labels = sorted(y.unique())
fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5))

for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred, labels=species_labels)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=species_labels, yticklabels=species_labels,
        ax=ax, linewidths=0.5,
    )
    ax.set_title(f"{name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

# -------------------------------------------------------------------
# 8. Feature importance (Random Forest)
# -------------------------------------------------------------------
rf_model = models["Random Forest"]
feature_names = X.columns
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
plt.bar(range(len(feature_names)), importances[indices], color="seagreen")
plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
plt.title("Feature Importance — Random Forest")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.show()

# -------------------------------------------------------------------
# 9. Conclusion
# -------------------------------------------------------------------
best_model_name = max(results, key=lambda m: results[m]["Accuracy"])
print("\n" + "=" * 55)
print("       FINAL SUMMARY — Penguin Classification")
print("=" * 55)
print(summary_df.to_string(index=False))
print(f"\nBest model: {best_model_name} (Accuracy: {results[best_model_name]['Accuracy']:.4f})")
