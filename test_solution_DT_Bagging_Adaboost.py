# -*- coding: utf-8 -*-
"""
Created on Mon Aug  4 06:42:00 2025

@author: user
"""

# -----------------------------
# Question 1: Decision Tree - Titanic
# -----------------------------
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt

# Load and preprocess data
titanic = sns.load_dataset("titanic")
df = titanic[["pclass", "sex", "age", "fare", "embarked", "survived"]].dropna()

# Encode categorical variables
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
df["sex"] = le_sex.fit_transform(df["sex"])
df["embarked"] = le_embarked.fit_transform(df["embarked"])

# Split data
X = df.drop("survived", axis=1)
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Decision Tree
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

# Plot tree
plt.figure(figsize=(20, 10))
plot_tree(clf, feature_names=X.columns, class_names=["Not Survived", "Survived"], filled=True)
plt.show()

# Interpretation example:
# Rule 1: If sex = 0 (female) and pclass = 1 -> likely survived
# Rule 2: If sex = 1 (male) and age > 30 and fare < 20 -> likely not survived

# -----------------------------
# Question 2: Decision Tree - Iris
# -----------------------------
from sklearn.datasets import load_iris

iris = load_iris()
df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
df_iris['species'] = iris.target

X = df_iris.drop("species", axis=1)
y = df_iris["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf_iris = DecisionTreeClassifier(random_state=42)
clf_iris.fit(X_train, y_train)

plt.figure(figsize=(15, 8))
plot_tree(clf_iris, feature_names=X.columns, class_names=iris.target_names, filled=True)
plt.show()

# First feature used: petal width (typically)
# Petal length and width are most informative for classification accuracy

# -----------------------------
# Question 3: Bagging - Titanic
# -----------------------------
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import cross_val_score

bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(), n_estimators=50, random_state=42)

bagging_scores = cross_val_score(bagging, X, y, cv=5)
dt_scores = cross_val_score(DecisionTreeClassifier(), X, y, cv=5)

print("Bagging Accuracy (CV mean):", np.mean(bagging_scores))
print("Decision Tree Accuracy (CV mean):", np.mean(dt_scores))

# Interpretation:
# Bagging typically reduces overfitting by averaging multiple models

# -----------------------------
# Question 4: Boosting - Breast Cancer
# -----------------------------
# AdaBoost solution for sklearn.datasets.load_breast_cancer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler

# ---------------------------
# 1. Load data -> DataFrame
# ---------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")
df = pd.concat([X, y], axis=1)

print("Dataset shape:", df.shape)
print("Class distribution:\n", df['target'].value_counts())

# ---------------------------
# 2. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Optional: scale features (AdaBoost doesn't require scaling but it doesn't hurt)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# 3. Train AdaBoostClassifier
# Use a decision stump (depth=1) as the weak learner (common practice)
# ---------------------------
base_estimator = DecisionTreeClassifier(max_depth=1, random_state=42)
ada = AdaBoostClassifier(
    estimator=base_estimator,   # in older sklearn versions this param name is 'base_estimator'
    n_estimators=150,
    learning_rate=0.8,
    algorithm='SAMME.R',        # default, uses probabilities for better performance
    random_state=42
)

ada.fit(X_train_scaled, y_train)

# ---------------------------
# 4. Evaluation: Accuracy & ROC-AUC
# ---------------------------
y_pred = ada.predict(X_test_scaled)
y_prob = ada.predict_proba(X_test_scaled)[:, 1]  # probability for positive class

acc = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

print(f"Test Accuracy: {acc:.4f}")

print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))


# Confusion matrix heatmap
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Test)')
plt.tight_layout()
plt.show()
