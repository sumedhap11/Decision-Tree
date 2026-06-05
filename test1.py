# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 09:22:32 2025

@author: sumed
"""

#Q1
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt

# Load Titanic dataset
titanic = sns.load_dataset("titanic")

# Select relevant features
df = titanic[["survived", "pclass", "sex", "age", "fare", "embarked"]]

# Handle missing values
df["age"].fillna(df["age"].median(), inplace=True)
df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)
le = LabelEncoder()

df["sex"] = le.fit_transform(df["sex"])          # male=1, female=0
df["embarked"] = le.fit_transform(df["embarked"])  # C=0, Q=1, S=2

X = df.drop("survived", axis=1)
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

plt.figure(figsize=(20,10))
plot_tree(model, feature_names=X.columns, filled=True, rounded=True)
plt.show()

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)

##########################
#Q2
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import pandas as pd
import matplotlib.pyplot as plt
# Load iris dataset
data = load_iris()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df["species"] = data.target

print(df.head())
print(df.groupby("species").mean())
X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
plt.figure(figsize=(20,10))
plot_tree(model, feature_names=X.columns, class_names=data.target_names,
          filled=True, rounded=True)
plt.show()

######################
#Q3
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

titanic = sns.load_dataset("titanic")

# Select required features
df = titanic[["survived", "pclass", "sex", "age", "fare", "embarked"]]

# Handle missing values
df["age"].fillna(df["age"].median(), inplace=True)
df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)

le = LabelEncoder()

df["sex"] = le.fit_transform(df["sex"])         # female=0, male=1
df["embarked"] = le.fit_transform(df["embarked"]) # C=0, Q=1, S=2
X = df.drop("survived", axis=1)
y = df["survived"]
# Base decision tree
tree = DecisionTreeClassifier(random_state=42)

# Bagging over Decision Trees
bag_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    random_state=42
)
# Standalone Decision Tree accuracy
tree_scores = cross_val_score(tree, X, y, cv=5)
bag_scores = cross_val_score(bag_model, X, y, cv=5)

print("Decision Tree Accuracy (CV):", tree_scores.mean())
print("Bagging Accuracy (CV):", bag_scores.mean())

########3
#Q4
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
data = load_breast_cancer()

# Convert to DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print(df.head())
print(df['target'].value_counts())   # Malignant vs. Benign
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=42
)
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
for n in [50, 100, 150, 200]:
    gb_tuned = GradientBoostingClassifier(n_estimators=n, random_state=42)
    gb_tuned.fit(X_train, y_train)
    print("n_estimators =", n, 
          "Accuracy =", gb_tuned.score(X_test, y_test))
for lr in [0.01, 0.05, 0.1, 0.2]:
    gb_tuned = GradientBoostingClassifier(learning_rate=lr, random_state=42)
    gb_tuned.fit(X_train, y_train)
    print("learning_rate =", lr, 
          "Accuracy =", gb_tuned.score(X_test, y_test))
for depth in [1, 2, 3]:
    gb_tuned = GradientBoostingClassifier(max_depth=depth, random_state=42)
    gb_tuned.fit(X_train, y_train)
    print("max_depth =", depth, 
          "Accuracy =", gb_tuned.score(X_test, y_test))
y_pred = gb.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Test Accuracy:", acc)
Test_Accuracy ~0.94 ,0.97














