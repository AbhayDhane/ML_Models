import pandas as pd

import kagglehub

# Download latest version
path = kagglehub.dataset_download("iabhishekofficial/mobile-price-classification")

print("Path to dataset files:", path)

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import classification_report , accuracy_score
df1 = pd.read_csv(f"{path}/train.csv")
df1
df2 = pd.read_csv(f"{path}/test.csv")
df2

# create x and y

x = df1[df1.columns[:-1]]
y = df1['price_range']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=23)

# call all the models

knn_model = KNeighborsClassifier()

NB_model = GaussianNB()

lr_model = LogisticRegression()

svm_model = SVC()

# tRAIN ALL AT ONCES!

knn_model.fit(x_train,y_train)
NB_model.fit(x_train,y_train)
lr_model.fit(x_train,y_train)
svm_model.fit(x_train,y_train)

#testing

y_pred_knn =  knn_model.predict(x_test)

y_pred_NB =  NB_model.predict(x_test)

y_pred_lr =  lr_model.predict(x_test)

y_pred_svm =  svm_model.predict(x_test)

print(classification_report(y_test,y_pred_knn))

print(classification_report(y_test,y_pred_NB))

print(classification_report(y_test,y_pred_lr))
print(classification_report(y_test,y_pred_svm))

#My analysis knn looks best 😎

df2.drop(columns= ["id"],inplace = True)  # PREPROCESSING

df2.columns

final_pred =  knn_model.predict(df2)

final_pred

df2["Predicted_price"] = final_pred

df2.to_csv("Predicted_mobile_price.csv")
