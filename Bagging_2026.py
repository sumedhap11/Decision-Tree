# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 09:38:17 2026

@author: sumed
"""

import pandas as pd
import numpy as np

df=pd.read_csv("C:\7-Desision_Tree\diabetes_puma.csv")
df.head()

df.isnull().sum()
df.describe()
df.Outcome.value_counts()

X=df.drop("Outcome",axis=1)
y=df["Outcome"]

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(
    X_scaled,
    y,
    stratify=y,
    random_state=10)

y_train.value_counts()
y_test.value_counts()

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

dt_scores=cross_val_score(
    DecisionTreeClassifier(),
    X,
    y,
    cv=5)

df_cv_mean =  dt_scores.mean()

print("Decision Tree CV Accuracy:",dt_cv_mean)

from sklearn.ensemble import BaggingClassifier
bag_model=BaggingClassifier(
estimator=DecisionTreeClassifier(),
n_estimators=100,
max_samples=0.8,
oob_score=True,
random_state=0)

bag_model.fit(X_train,y_train)

print("Bagging OOB Score:",bag_model.oob_score_)
print("Bagging Test Acuracy:",bag_model.score(X_test,y_test))

bag_cv_scores=cross_val_score(
     bag_model,
     X,
     y,
     cv=5)
bag_cv_mean=bag_cv_scores.mean()
print("Bagging ")

from sklearn.ensemble import RandomForestClassifier
rf_scores=cross_val_score(
    RandomForestClassifier(
        n_estomators=50,
        random_state=0),
    X,
    y,
    cv=5)
    
rf_cv_mean=rf_scores.mean()
print("Random Forest CV Accuracy:",rf_cv_mean)

print("\nFINAL MODEL CAMPARISION")
print("--------")
print("Decision Tree CV Accuracy:",round(dt_cv_mean,4))
print("Bagging CV Accuracy :",round(bag_cv_mean,4))
print("Random Forest CV Accuracy :",round(rf_cv_mean,4))






