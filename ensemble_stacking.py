# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 10:35:08 2025

@author: sumed
"""
from sklearn.ensemble import StackingClassifier as SKStacking
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbours import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn import model_selection
from sklearn import datasets

iris=datasets.load_iris()
X,y=iris.data[:,1:3],iris.target

estimators=[
    ('knn',KNeighborsClassifier(n_neighbors=1)),
    ('rf',RandomForestClassifier(random_state=1)),
    ('gnb',GaussianNB())]
stack=SKStacking(estimators=estimators,
                 final_estimator=LogisticRegression(max_iter=500),
                 cv=3)
scores=model_selection.cross_val_score(stack,X,y,cv=3,scoring='accuracy')
print("Stacking(sklearn) CV accuracy:",scores.mean())
############
