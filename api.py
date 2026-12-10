from fastapi import FastAPI
from pydantic import BaseModel, Field
from predict import predict
app=FastAPI(title="Churn Intelligence")
class Customer(BaseModel):
    tenure:int=Field(ge=0,le=120)
    MonthlyCharges:float=Field(ge=0)
    TotalCharges:float=Field(ge=0)
    Contract:str
    InternetService:str
    TechSupport:str
    PaymentMethod:str
    OnlineSecurity:str
@app.get("/health")
def health():
    return {"status":"ok"}
@app.post("/predict")
def score(customer:Customer):
    return predict(customer.model_dump())
