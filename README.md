# Simple Churn Prediction Model

 Supervised machine learning pipeline predicting customer churn (`Churn Value`) on the Telco Customer Churn dataset using `scikit-learn` .
--- 
## Overview & Model Choice
Customer churn datasets are imbalanced (`1,035` non-churners vs. `374` churners in the `20%` test split, `n = 1,409`). During experimentation across Logistic Regression, SVC, Random Forest, and XGBoost:
- **XGBoost** achieved higher overall accuracy (`0.803`) and precision (`0.66`), but missed more churners (`176` false negatives, `0.53` recall, `0.588` F1).
- **Random Forest** (`0.630` F1, `0.77` recall) and **SVC** (`0.627` F1, `0.79` recall) captured more churners at the cost of higher compute and more false alarms.
- **Logistic Regression** was selected for the final pipeline because it provides strong churn recall and F1 with fast training/inference and straightforward feature interpretability.
---
## Pipeline and Preprocessing

- **Feature filtering:** drops identifier, geographic, target-duplicate, and leakage columns (`CustomerID`, `Count`, `City`, `State`, `Country`, `Zip Code`, `Churn Score`, `Lat Long`, `Churn Reason`, `CLTV`, `Churn Label`).
- **Numeric features** (`Tenure Months`, `Monthly Charges`, `Total Charges`): coerced to numeric (`errors="coerce"`), median-imputed (`SimpleImputer(strategy="median")`), standardized (`StandardScaler`).
- **Categorical features:** most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) and one-hot encoding (`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`).
- **Validation & tuning:** stratified `80/20` train/test split (`random_state=42`). Hyperparameters tuned with 4-fold CV on the training set (`GridSearchCV`, `scoring="f1"`) over `C` (`[0.1, 1, 10]`) and `l1_ratio` (`[0, 1]`). The test set is used only for final evaluation.
- **Artifacts:** `churn_lr_pipeline.joblib` (full fitted pipeline) and `metrics.json` (test metrics).
---
## API endpoint
--**Input validation:**wiht the pydantic(BaseModel) module.
--**contextmanager:**for data persistance instead of loading the model and metrics form memory at each server start aynccontextmanager loads them and keeps server runnning and resets model and metrics when server shutsdown  . 

## Latest Results (Test Set, n = 1,409)
- **Search grid (`lr_params`):** `model__C` in `[0.1, 1, 10]`, `model__l1_ratio` in `[0, 1]` (selected `l1_ratio = 1` / L1 regularization with `liblinear`).
- **F1 score:** `0.6165`
- **roc_auc:** `0.848771`
---
**Confusion Matrix/classification report:**

``` text
confusion matrix:

[[756 279]
 [ 83 291]]
 
 classification report:
 
 precision    recall  f1-score   support

           0       0.90      0.73      0.81      1035
           1       0.51      0.78      0.62       374

    accuracy                           0.74      1409
   macro avg       0.71      0.75      0.71      1409
weighted avg       0.80      0.74      0.76      1409
```
---
## Setup & Usage

```bash
uv sync
uv run python model.py                 # train, writes churn_lr_pipeline.joblib + metrics.json
uv run uvicorn app:app --reload        # run the API at http://localhost:8000/docs
```

### Docker

```bash
docker build -t churn .
docker run -p 8000:8000 churn
```

### Deployment

## API

**Live demo:** https://churn-rlsd.vercel.app/docs

- **Input validation:** request bodies are validated with Pydantic (`BaseModel`).
- **Lifespan:** the model and metrics are loaded once at server startup with an `asynccontextmanager` lifespan handler and released at shutdown, instead of being reloaded on every request.

