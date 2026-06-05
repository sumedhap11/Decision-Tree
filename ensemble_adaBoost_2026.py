# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 09:46:26 2026

@author: sumed
"""

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import warnings
warnings
loan_data=pd.read_csv("C:/7-Desision_Tree/income.csv")
X=loan_data.iloc[:,0:6]
y=loan_data.iloc[:,6]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2)

ada_model=AdaBoostClassifier(
    n_estimator=100,
    learning_rate=1)

ada_model.fit(X_train,y_train)
y_pred=ada_model.predict(X_test)

print("Accuracy using Decision stump as base learner:",
      metrics.accuracy_score(y_test,y_pred))

lr=LogisticRegression()
ada_model_lr=AdaBoostClassifier(
    n_estimatores=50,
    estimator=lr,
    learning_rate=1)

ada_model_lr.fit(X_train,y_train)

y_pred_lr=ada_model_lr.predict(X_test)

print("Accuracy using Logistic Regression as base learner:",
      metrics.accuracy_score(y_test,y_pred_lr))

