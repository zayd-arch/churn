import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

extracting = pd.read_excel("Telco_customer_churn.xlsx")

df=extracting.drop(columns=['CustomerID','Count','City','State','Country','Zip Code','Churn Score','Churn Reason','CLTV','Churn label'])

#print(df.duplicated().sum()) #0 dups
#print(df.isna().sum())#only 5174 nulls in churn reason

X=df.drop(columns=['Churn Value'])
y=df['Churn Value']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

model=Pipeline([
    ('imputer',IterativeImputer()),
    ('regression',RandomForestClassifier()),
])
model.fit(X_train,y_train)



corr=df.corr()
sns.heatmap(corr,
              xticklabels=corr.columns,
        yticklabels=corr.columns,
        cbar=True ,cmap='viridis', annot=True)
plt.figure(figsize=(20,5))
plt.show()
