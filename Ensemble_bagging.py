# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 10:31:39 2025

@author: sumed
"""

import pandas as pd
df=pd.read_csv('c:/7-desision_tree/diabetes_puma.csv')
df.head()
df.isnull().sum()
df.describe()
df.Outcome.value_counts()
#There is slight imbalance in our dataset
X=df.drop('Outcome',axis="columns")
y=df.Outcome

'''
X contains all features except outcome.
y contains the target variable (0 or 1).
'''
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
X_scaled[:3]

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,stratify=y,random_state=10)
X_train.shape
X_test.shape
y_train.value_counts()

y_test.value_counts()

from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

scores=cross_val_score(DecisionTreeClassifier(),X,y,cv=5)
scores
score=scores.mean()
print(score)

'''
uses 5-fold cross -validation: data is split into 5 parts,
trains on 4 and tests on 1 (repeated 5 times)
reports ean accuracy~0.719
This is a
'''
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

bag_model=BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=0.8,
    oob_score=True,
    random_state=0)

bag_model.fit(X_train,y_train)
print("OOB Score:",bag_model.oob_score_)
bag_model.fit(X_train,y_train)
bag_model.oob_score_
bag_model.score(X_test,y_test)

'''
Bagging improves accuracy over a standalone decision tree,
OOB score is  like cross validation but without needing a separate test set
what is OOB(out-of-bag) score?
oob score is a way to evaluate the performmance of 
ensemble models like bagging and random forests without needing a seaparate validation set or cross validation.
ehat happens in bagging?
when you use Bagging(Boostsrap Aggregating):
for each estimator a random sample is drwawn from the training data.
Typically each boostrap sample contains ~63% of the training instances.

the remaining ~**37% of the data is not used to train
that specific tree -these are called out-of-bag (OOB) samples
    
'''
bag_model.score(X_test,y_test)
bag_model=BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=0.8,
    oob_score=True,
    random_state=0)

scores=cross_val_score(bag_model,X,y,cv=5)
scores
scores.mean()

from sklearn.ensemble import RandomForestClassifier
scores=cross_val_score(RandomForestClassifier(n_estimators=50),X,y,cv=5)
scores.mean()
###########














