# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 10:16:05 2025

@author: sumed
"""

import pandas as pd
from sklearn.datasets import load_digits
digits=load_digits()
dir(digits)

df=pd.DataFrame(digits.data)
df.head()

df['target']=digits.target
df[0:12]

X=df.drop('target',axis='columns')
y=df.target
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

from sklearn.ensemble import RandomForestClassifier
model=RandomForestClassifier(n_estimators=20)
model.fit(X_train,y_train)
model.score(X_test,y_test)
y_predicted=model.predict(X_test)

from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_predicted)
cm

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(10,7))
sns.heatmap(cm,annot=True)
plt.clabel('Predicted')
plt.ylabel('Truth')

'''
Higher the diagonal values better is the  accuracy
off-diagonal cells are representing errors
predicted vs actual
Example:In column 1,1 data point is misclassified
Actual is 4
'''