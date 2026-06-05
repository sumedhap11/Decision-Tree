# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 10:34:45 2025

@author: sumed
"""
import pandas as pd
df=pd.read_csv("c:/7-Desision_tree/movies_classification.csv")
df.head()
df.columns
df.dtypes
#
df=pd.get_dummies(df,columns=["3D_available","Genre"],drop_first=True)

#############
#
predictors=df.loc[:,df.columns!="Start_Tech_Oscar"]
target=df["Start_Tech_Oscar"]
#########
#
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(predictors,target,test_size=0.2,random_state=0)
from sklearn.ensemble import GradientBoostingClassifier
grand_boost=GradientBoostingClassifier()
grand_boost.fit(X_train,y_train)
#
pred1=grand_boost.predict(X_test)
from sklearn.metrics import accuracy_score,confusion_matrix
accuracy_score(y_test,pred1)
confusion_matrix(y_test,pred1)
#######
#Evaltion on traing data
pred2=grand_boost.predict(X_train)
accuracy_score(y_train,pred2)
############
#
grand_boost1=GradientBoostingClassifier(leraning_rate=0.02,
                                        n_estimators=5000,max_depth=1)
'''
learning_rate=0.02
controls how much each new tree contributes to the overall prediction.

'''
grand_boost1.fit(X_train,y_train)
#######

from sklearn.metrics import accuracy_score,confusion_matrix
pred3=grand_boost1.predict(X_test)
accuracy_score(y_test,pred3)
confusion_matrix(y_test,pred3)
####
pred4=grand_boost1.predict(X_train)
accuracy_score(y_train.pred4)
