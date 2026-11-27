import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# ==========================================
# 1. Data Loading & Preprocessing
# ==========================================
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# Drop non-predictive / high-missing columns
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

# Encode categorical variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True, dtype=int)

# Separate features (X) and target variable (y)
X = df.drop(columns=['Survived'])
y = df['Survived']

# Train-Test Split (80% training, 20% testing, stratified by target)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Feature Scaling (for distance/gradient-based models like Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 2. Model Training
# ==========================================
models = {
    "Logistic Regression": (LogisticRegression(random_state=42, max_iter=1000), True),
    "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42), False)
}

results = []
predictions = {}
probabilities = {}

for name, (model, use_scaled) in models.items():
    X_tr = X_train_scaled if use_scaled else X_train
    X_te = X_test_scaled if use_scaled else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    predictions[name] = y_pred
    probabilities[name] = y_prob

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
    })

# ==========================================
# 3. Model Evaluation & Comparison
# ==========================================
results_df = pd.DataFrame(results)
print("--- MODEL PERFORMANCE COMPARISON ---")
print(results_df.to_string(index=False), "\n")

best_model_name = results_df.sort_values(by="F1-Score", ascending=False).iloc[0]["Model"]
print(f"--- DETAILED CLASSIFICATION REPORT ({best_model_name}) ---")
print(classification_report(y_test, predictions[best_model_name]))

# ==========================================
# 4. Evaluation Visualizations
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Confusion Matrix for the Best Model
cm = confusion_matrix(y_test, predictions[best_model_name])
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Did Not Survive", "Survived"],
    yticklabels=["Did Not Survive", "Survived"],
    ax=axes[0]
)
axes[0].set_title(f"Confusion Matrix — {best_model_name}", fontweight='bold')
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("Actual Label")

# Plot 2: ROC Curves Comparison
for name, y_prob in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    axes[1].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2)

axes[1].plot([0, 1], [0, 1], "k--", label="Random Baseline (AUC = 0.500)")
axes[1].set_title("ROC-AUC Curve Comparison", fontweight='bold')
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("project_04_classification_results.png", dpi=300)
plt.show()