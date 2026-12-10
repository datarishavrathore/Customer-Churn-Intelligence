from api import Customer
import pytest
from pydantic import ValidationError
def test_negative_tenure():
    with pytest.raises(ValidationError):
        Customer(tenure=-1,MonthlyCharges=20,TotalCharges=20,Contract="One year",InternetService="DSL",TechSupport="Yes",PaymentMethod="Mailed check",OnlineSecurity="Yes")
def test_prediction():
    from predict import predict
    result=predict(dict(tenure=12,MonthlyCharges=70,TotalCharges=840,Contract="Month-to-month",InternetService="DSL",TechSupport="No",PaymentMethod="Electronic check",OnlineSecurity="No"))
    assert 0<=result["probability"]<=1
