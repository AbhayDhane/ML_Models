import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv('diabetes.csv')
df

scalar = MinMaxScaler()

df.columns
for col in df.columns:
  df[col] = scalar.fit_transform(df[[col]])
x = df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
       'BMI', 'DiabetesPedigreeFunction', 'Age']]

y = df['Outcome']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state = 32)

knn = KNeighborsClassifier()
knn.fit(x_train,y_train)
print(classification_report(y_test,y_pred))
import matplotlib.pyplot as plt
import seaborn as sns
sns.scatterplot(x="Age",y='BloodPressure',data = df)
