# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 09:35:06 2026

@author: sumed
"""
import pandas  as pd
from sklearn.tree import DecisionTreeClassifier
from collections import Counter

#step1

data = {
    'id': [0, 1, 2, 3, 4, 5],
    'x0': [4.3, 3.9, 2.7, 6.6, 6.5, 2.7],
    'x1': [4.9, 6.1, 4.8, 4.4, 2.9, 6.7],
    'x2': [4.1, 5.9, 4.1, 4.5, 4.7, 4.2],
    'x3': [4.7, 5.5, 5.0, 3.9, 4.6, 5.3],
    'x4': [5.5, 5.9, 5.6, 5.9, 6.1, 4.8],
    'y':  [0, 0, 0, 1, 1, 1]
}

df=pd.DataFrame(data)

#step2

bootstrap_samples = [
    [2, 0, 2, 4, 5, 5],
    [2, 1, 3, 1, 4, 4],
    [4, 1, 3, 0, 0, 2],
    [3, 3, 2, 5, 1, 2]
]

trees=[]
for i, sample_ids in enumerate(bootstrap_samples):
    sample_df=df.iloc[sample_ids]
    X_sample=sample_df.drop(['id','y'],axis=1)
    y_sample=sample_df['y']
    
    tree=DecisionTreeClassifier(
        criterion='gini',
        max_depth=3,
        random_state=42)
    
    tree.fit(X_sample,y_sample)
    trees.append(tree)
    print(f"Tree {i+1} trained on IDs:{sample_ids}")
    
test_point=pd.DataFrame([{
    'x0':5.8,
    'x1':4.5,
    'x2':4.4,
    'x3':4.2,
    'x4':5.7}])

print("\nTest Point:")
print(test_point)

predictions=[]
for i , tree in enumerate(trees):
    pred=tree.predict(test_point)[0]
    
    predictions.append(pred)
    
vote_count=Counter(predictions)
final_prediction=vote_count.most_commmon(1)[0][0]

print("\n Majority Voting Result")
print("Votes from trees:",dict(vote_count))
print("Final Predicted Class:",final_prediction)


    