import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score,accuracy_score,f1_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


extracting=pd.read_excel('Telco_customer_churn.xlsx')

df = extracting.drop(
    columns=[
        "CustomerID",
        "Count",
        "City",
        "State",
        "Country",
        "Zip Code",
        "Churn Score",
        "Lat Long",
        "Churn Reason",
        "CLTV",
        "Churn Label",
    ]
)

cat_cols = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

num_cols = ["Tenure Months", "Monthly Charges", "Total Charges"]


# Keep only columns that actually exist in df
cat_cols = [c for c in cat_cols if c in df.columns]
num_cols = [c for c in num_cols if c in df.columns]

for c in num_cols:
    df[c]=pd.to_numeric(df[c], errors="coerce")


X=df[cat_cols+num_cols]
y=df['Churn Value']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

cat_trans=Pipeline([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

num_trans=Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler()),
])

preprocessor=ColumnTransformer([
    ('cat',cat_trans,cat_cols),
    ('num',num_trans,num_cols),
])

lr_params={
    #used liblinear since the girdsearch gave me l1_ration=1
    "model__C": [0.1, 1, 10, 100],
    "model__l1_ratio":[0,1],
    "model__class_weight":[None,"balanced"],
}

rfc_params={
    "model__max_depth":[5,10,15,20],
    "model__min_samples_split":[2,3,4,5,6],
    "model__n_estimators":[100,200,300,400],
    "preprocessor__num__imputer__strategy":["mean","median"],
}

svc_params={
    "model__C":[0.01,0.1,1,10,100],
    "model__kernel":['rbf'],
    "model__class_weight":['balanced',None],
    "preprocessor__num__imputer__strategy":['mean','median'],
}

pipe=Pipeline([
    ('preprocessor',preprocessor),
    ('model',LogisticRegression(C=1,class_weight='balanced',l1_ratio=1,solver='liblinear')),
])


grid=GridSearchCV(
    estimator=pipe,
    param_grid=svc_params,
    scoring='f1',
    cv=4,
    n_jobs=-1
)
#grid.fit(X_train,y_train)
#print("Best CV F1:", grid.best_score_)
#print("Best params:", grid.best_params_)
pipe.fit(X_train,y_train)
pred=pipe.predict(X_test)


prediction=pipe.predict(X_test)
print("confusion matrix: \n",confusion_matrix(y_test,pred),"\n")
print("f1 score :",f1_score(y_test,pred))
print("accuracy score :",accuracy_score(y_test,pred))
print("r2 score :",r2_score(y_test,pred))

'''
RandomforestClasifier:

confusion matrix:
 [[932 103]
 [172 202]]

f1 score : 0.5949926362297496
accuracy score : 0.8048261178140526
r2 score : -0.000994600738846163

-logistic regression:

confusion matrix:
 [[757 278]
 [ 82 292]]

f1 score : 0.6186440677966102
accuracy score : 0.7444996451383961
r2 score : -0.3103929318763077

SVC:

confusion matrix:
 [[761 274]
 [ 78 296]]

f1 score : 0.6271186440677966
accuracy score : 0.7501774308019872
r2 score : -0.2812730889457231

'''
