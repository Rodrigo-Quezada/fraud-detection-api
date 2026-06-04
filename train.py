from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
import joblib
df=pd.read_csv("creditcard.csv")
X=df.drop('Class',axis=1)
y=df['Class']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,
random_state=42,stratify=y)
# model=RandomForestClassifier(n_estimators=100,class_weight='balanced',
# random_state=42,n_jobs=-1)
'''model=RandomForestClassifier(n_estimators=100,max_depth=10,
min_samples_split=10,min_samples_leaf=5,class_weight='balanced',
random_state=42,n_jobs=-1)
model.fit(X_train,y_train)
joblib.dump(model, "modelos/fraud_rf.pkl")'''
pipeline=Pipeline([("model",RandomForestClassifier(n_estimators=100,max_depth=10,class_weight="balanced",
random_state=42))])
pipeline.fit(X_train,y_train)
joblib.dump(pipeline,"modelos/fraud_pipeline.pkl")
model=joblib.load("modelos/fraud_pipeline.pkl")
rf=model.named_steps['model']
# y_pred=model.predict(X_test)
y_proba=model.predict_proba(X_test)[:,1]
threshold=0.8
y_pred=(y_proba>threshold).astype(int)
print('para threshold = 0.8 se tiene: ')
print(classification_report(y_test,y_pred))
print()
feature_importance=pd.DataFrame({'feature' : X_train.columns,
'importance' : rf.feature_importances_})
feature_importance=feature_importance.sort_values(by='importance',
ascending=False)
print(feature_importance.head(10))
print()
y_train_pred=model.predict(X_train)
print(classification_report(y_train,y_train_pred))
print()
scores=cross_val_score(model,X,y,cv=5,scoring='f1')
print(scores)
print(scores.mean())