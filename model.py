import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import( train_test_split,
                                     GridSearchCV,)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import classification_report,f1_score,confusion_matrix,roc_auc_score
from sklearn.linear_model import LogisticRegression

import joblib
import json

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
    "model__C": [0.1, 1, 10],
    "model__l1_ratio":[0,1],
}
xgbclassifier_params={
    "model__n_estimators":[100,200,300,400],
    "model__max_depth":[2,3,4,5],
    "model__learning_rate":[0.003,0.1,0.3],

}



pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(random_state=42,solver='liblinear',class_weight='balanced',max_iter=1000)),

])

grid=GridSearchCV(
    estimator=pipe,
    param_grid=lr_params,
    scoring='f1',
    cv=4,
    n_jobs=-1
)

grid.fit(X_train,y_train)
y_pred=grid.predict(X_test)
y_proba = grid.predict_proba(X_test)[:, 1]
metrics = {
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "clf_report": classification_report(y_test, y_pred),
    "best_params": grid.best_params_,
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f)
joblib.dump(grid.best_estimator_, "churn_lr_pipeline.joblib")
