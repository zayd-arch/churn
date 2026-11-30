import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score,accuracy_score,f1_score,confusion_matrix
from sklearn.linear_model import LogisticRegression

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
    ('imputer',SimpleImputer(strategy='mean')),
])

preprocessor=ColumnTransformer([
    ('cat',cat_trans,cat_cols),
    ('num',num_trans,num_cols),
])

RFC_params={
"model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5, 10],
    "preprocessor__num__imputer__strategy": ["mean", "median"],
}
pipe=Pipeline([
    ('preprocessor',preprocessor),
    ('model',RandomForestClassifier()),
])


grid=GridSearchCV(
    estimator=pipe,
    param_grid=RFC_params,
    scoring='f1',
    cv=4,
    n_jobs=-1
)
grid.fit(X_train,y_train)
print("Best CV F1:", grid.best_score_)
print("Best params:", grid.best_params_)
#pred=pipe.predict(X_test)


#prediction=pipe.predict(X_test)
#print("confusion matrix: \n",confusion_matrix(pred,y_test),"\n")
#print("f1 score :",f1_score(pred,y_test))
#print("accuracy score :",accuracy_score(pred,y_test))
#print("r2 score :",r2_score(pred,y_test))

'''
RandomforestClasifier:
-confusion matrix: tried tuning the hypr parameters mainly n_estimators and max_samples r2 score went banans
this is the best shot RFC gets

[[919 177]
 [116 197]]

f1 score : 0.5735080058224163
accuracy score : 0.7920511000709723
r2 score : -0.20343800284508284

logisticregression:
confusion matrix:
-scored better than RFC
 [[914 155]
 [121 219]]

f1 score : 0.6134453781512605
accuracy score : 0.8041163946061036
r2 score : -0.06994992571397152


'''
