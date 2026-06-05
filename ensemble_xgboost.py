# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 09:06:54 2025

@author: sumed
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold,RandomizedSearchCV
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

#1 load data(update path if needed)
path="C:/7-desision_tree/movies_classification.csv"
df=pd.read_csv(path)

#basic checks
print("Shape:",df.shape)
print(df.head())
print(df.info())
print("Missing values per column:\n",df.isnull().sum())
target_col="Start_Tech_Oscar"
print("Target distribution:\n",df[target_col].value_counts())
cat_cols=df.select_dtypes(include=['object','category']).columns.tolist()
cols_to_dummy=list(set(cat_cols+[c for c in['3D_available','Genre']if c in df.columns]))
print("Converting to dummies:",cols_to_dummy)
df=pd.get_dummies(df,columns=cols_to_dummy,drop_first=True)

#prepare X,y and split
X=df.drop(columns=[target_col])
y=df[target_col].astype(int)
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0,stratify=y)

#baseline model
baseline=xgb.XGBClassifier(use_label_encoder=False,eval_metric='logloss',random_state=42,n_jobs=-1)
baseline.fit(x_train,y_train)
y_pred_baseline=baseline.predict(x_test)
print("Baseline Accuracy:",accuracy_score(y_test,y_pred_baseline))
print(classification_report(y_test,y_pred_baseline))

#Randomized search for tuning (ref presentation)

param_dist = {
    'n_estimators': [100, 300, 500, 800, 1200],
    'max_depth': [3, 4, 5, 6, 7, 9],
    'learning_rate': [0.01, 0.03, 0.05, 0.08, 0.1],
    'gamma': [0, 0.05, 0.1, 0.2, 0.3],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha': [0, 0.001, 0.01, 0.1, 1],
    'reg_lambda': [0.1, 1, 5, 10]
}

xgb_clf=xgb.XGBClassifier(use_label_encoder=False,eval_metric='logloss',random_state=42,n_jobs=-1)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
rs=RandomizedSearchCV(xgb_clf,
                      param_distributions=param_dist,
                      n_iter=60,
                      scoring='f1',
                      n_jobs=-1,
                      cv=cv,
                      random_state=42,
                      verbose=2)
rs.fit(x_train,y_train)
print("Best param:",rs.best_params_)
print("Best CVf1:",rs.best_score_)
best=rs.best_estimator_
y_pred=best.predict(x_test)
print("Tuned Accuracy:",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))
print("Confusion matrix:\n",confusion_matrix(y_test,y_pred))

#feature importances
fi=pd.DataFrame({'feature':X.columns,'importance':best.feature_importances_}).sort_values('importance',ascending=False)
print(fi.head(20))

plt.figure(figsize=(8,6))
plt.barh(fi['feature'].head(20)[::-1],fi['importance'].head(20)[::-1])
plt.xlabel('Importance')
plt.title('Top 20 feature importances (XGBoost)')
plt.tight_layout()
plt.show()
##############
#Why accuracy is stuck at 62%
1. All models are converging to the same accuracy
You already tried:
Logistic Regression
random Forest
XGBoost (default)
XGBoost(tuned)
GridSearch
Randomized Search
CV scores
All
The features simply do not cotain enough information to predict the target reliably
machine learning cannot create signal where none exists.
2. your dataset is very small
only 596 rows
After splitting:~400 train rows
Many categorical variables ->converted to many dummy variables
High dimensionality +small dataset=low generalization ability
Small datasets siply do not support high accuracy unless the problem is trivial
3. your target variable is extremely noisy
from the dataset:
Start_Tech_Oscar is influenced by:
Critics ratings
Technical innovation
Production quality,VFX quality
Real Oscar jury decisions
Industry factors (production house,director reputation)
Historical award patterns
But your dataset does not include any of these.

















































