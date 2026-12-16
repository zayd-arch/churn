#!/usr/bin/env python3

from pydantic import BaseModel
from fastapi import FastAPI,HTTPException,Request,Status
import json
import joblib
import pandas as pd
from contextmanager import asynccontextmanager

class Datainput(BaseModel):
    #features goes here
    pass
class predictionResponse(BaseModel):
    #metrics
    class_idx:str
    predicted_class:str

@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.model=joblib.load('model.joblib')
    with open('metrics.json','r', encoding='utf-8') as f:
        app.state.metrics=json.load(f)
    app.state.target_names=['yes', 'no']
    try:
        yield
    finally:
        app.state.model=None
        app.state.metrics=None

app= FastAPI("churn predictor " ,lifespan=lifespan)

@app.get('/predict_churn',response_model=predictionResponse)
async def predict(load:Datainput, req:Request) -> predictionResponse:
    model=getattr(req.app.state,"model",None)
    metrics=getattr(req.app.state,"metrics",None)
    target_names=getattr(req.app.state,"tagert_name",["yes", "no"])

    if model is None or metrics is None :
        raise HTTPException(status_code=500,detail='unloaded model pr metrics')

    features=pd.Dataframe([load.model_dump()])
    features.columns=(c.replace("_","") for c in features.columns)

    try:
        idx=int(model.predict(features)[0])
        predicted_class=target_names[idx]
    except Exception as exc:
        raise HTTPException(detail=f"failed prediction : {exc}")from exc

    best_params=metrics.get("best_params",{})
    best_params_str=(best_params if isinstance(best_params,str) else json.dumps(best_params))

    return {
        #each_metric=metrics['name of metric']
        #as for those loaded from the


    }
