# -*- coding: utf-8 -*-
"""
Created on Thu Jan 22 23:14:36 2026

@author: sumed
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn import preprocessing
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,confusion_matrix

salary_train=pd.read_csv("C:\7-Desision_Tree\SalaryData_Train.csv")
salary_test=pd.read_csv("C:\7-Desision_Tree\SalaryData_Test.csv")

print(salary_train.head())

print("\nData Types:\n",salary_train.dtypes)
print("\nSummary Statistics:\n",salary_train.describe())

print("\nMissing Values (Train):\n",salary_train.isna().sum())
print("\nMissing Values (Test):\n",salary_test.isna().sum())

print("\nMean:\n",salary_train.mean(numeric_only=True))

print("\nVariance:\n",salary_train.var(numeric_only=True))
print("\nSkewness:\n",salary_train.skew(numeric_only=True))
print("\nKurtosis:\n",salary_train.kurtosis(numeric_only=True))
#==========
#Exploratory data analysis (EDA) with inline Interfarence
#===========

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

salary=pd.read_csv('c:/7-Desision_Tree/SalaryData_Train.csv')

salary.head()
salary.info()
salary.describe()

salary['Salary'].value_counts()
sns.countplot(x='Salary',data=salary)
plt.show()

sns.displot(salary['age'],kde=True)
plt.show()

sns.displot(salary['capitalgain'],kde=True)
plt.show()

sns.displot(salary['capitalloss'],kde=True)
plt.how()

sns.boxplot(x=salary['age'])
plt.show()

sns.boxplot(x=salary['educationno'])
plt.show()

sns.boxplot(x=salary['hoursperweek'])
plt.show()

sns.boxplot(x=salary['capitalgain'])
plt.show()

sns.boxplot(x=salary['capitalloss'])
plt.show()

sns.heatmap(
    salary[['age','educationno','capitalgain',
            'capitalloss','hoursperweek']].corr(),
    annot=True,cmap='coolwarm')
plt.show()

sns.countplot(x='sex',hue='Salary',data=salary)
plt.show()

sns.countplot(y='workclass',data=salary)
plt.show()

sns.countplot(y='occupation',data=salary)
plt.show()

#############












