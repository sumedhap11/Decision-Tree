# -*- coding: utf-8 -*-
"""
Created on Fri Nov 14 10:33:49 2025

@author: sumed
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,cross_val_score,KFols
from sklearn.metrices import accuracy_score,classification_report,confusion_matrix

data=pd.read_csv("C:/7-desision_tree/movies_classification.csv")

data.head()
data.info()
data.isna().sum()
target=data["Start_Tech_Oscar"]
plt.xlabel("Oscar Rate");

plt.figure(figsize=(16,8))
numeric_df=data.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(),annot=True,smap='YlGnBu',fmt='.2f')
plt.show()

'''
All ratings are almost the same budget
production expose and trailerr views strongly impact movie collection.
oscar prediction is not linearly correlated with the features
meaning you must use Ml to find complex patterns
Be careful of multicolinearly
'''
sns.countplot(x='Genre',data=data,hue='Start_Tech_Oscar',palette='pastel')
plt.title('o chance based on Ticket Class ',fontsize=10)

'''
Drama and comedy movies have higher probability of getting
Start_Tech_Oscar compared to Thriller and Action.
Thriller movies show 
'''

sns.countplot(x='3D_available',data=data,hue='Start_Tech_Oscar',palatte='pastel')
plt.title('chance based on Ticket Class',fontsize=10)
#Obsevation
sns.set_context('notebook',font_scale=1.2)
fig,ax=plt.subplots(2,figsize=(20,13))
plt.suptitle('Distribution of Twitter_hastags and Collection based on target variable',fontsize=20)
ax1=sns.histplot(x='Twitter_hastags',data=data,hue='Start_Tech_Oscar',kde=True,ax=ax[0],palette='winter')
ax1.set(xlabel='Twitter_hashtags',title='Distribution of Twitter_hashtagsbased on target variable')
ax2=sns.histplot(x='Collection',data=data,hue='Start_Tech_Oscar',kde=True,ax=ax[1],palette='viridis')
ax2.set(xlabel='Collection',title='Distribution of fare based on target variable')
plt.show()

'''
Twitter hashtags  do not strongly infulence oscar chance.
Oscar-winning movies and non oscar movies have very similar hashtag activity.
Extremly popular movies on twiiter 
'''
data.hist(bins=30,figsize=(20,15),color='#005b96');

sns.boxplot(x=data["Twitter_hashtags"])
sns.boxplot(x=data["Marketing expense"])
sns.boxplot(x=data["Time_taken"])
sns.boxplot(x=data["Avg_age_actors"])

skew_df=pd.DataFrame(data.select_dtypes(np.number).columns,columns=['Feature'])
skew_df['Skew']=skew_df['Feature'].apply(lambda feature: skew(data[feature]))
skew_df['Skewed']=skew_df['Absolute Skew'].apply(lambda x: True if x >= 0.5 else False)
skew_df

for column in skew_df.query("Skewed==True")['Feature'].values:
    data[column]=np.log1p(data[column])
    
data.head()

#Encoding
data1=data.copy()
data1=pd.get_dummies(data1)
data1.head()
#scaling
data2=data1.copy()
sc=StandardScaler()
data2[data1.select_dtyoes(np.number).columns]=sc.fit_transform(data2[data1.select_dtypes(np.number).columns])
data2.drop(["Start_Tech_Oscar"],axis=1,inplace=True)
data2.head()

#spliting
data_f=data2.copy()
target=data["Start_Tech_Oscar"]
target=target.astype(int)
target
X_train,X_test,y_train,y_test=train_test_split(data_f,target,test_size=0.2,stratify=target,random_state=42)

#Modeling

from sklearn.ensemble import AdaBoostClassifier
#Evaluation on Testing Data
ada_clf=AdaBoostClassifier(learning_rate=0.02,n_estimators=5000)
confusion_matrix(y_test,ada_clf.predict(X_test))
accuracy_score(y_test,ada_clf.predict(X_test))

#evaluation on training data
accuracy_score(y_train,ada_clf.predict(X_train))
from sklearn.metrics import accuracy_score,confusion_matrix

#evaluation on testing data
confusion_matrix(y_test,ada_clf.predict(X_test))
accuracy_score(y_test,ada_clf.predict(X_test))
