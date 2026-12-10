import streamlit as st
from predict import predict
from pathlib import Path
import json
st.set_page_config(page_title="Churn Intelligence",page_icon="📊",layout="wide")
st.title("Customer Churn Intelligence")
if not Path("artifacts/model.joblib").exists():
    st.warning("Train the model first: python train.py")
    st.stop()
metrics=json.loads(Path("artifacts/metrics.json").read_text())
a,b,c=st.columns(3)
a.metric("Customers",metrics["rows"])
b.metric("Churn rate",f'{metrics["churn_rate"]:.1%}')
c.metric("Test ROC-AUC",f'{metrics["test_auc"]:.3f}')
st.subheader("Model comparison (cross-validation)")
st.bar_chart(metrics["cv_auc"])
with st.form("customer"):
    tenure=st.number_input("Tenure (months)",0,120,12)
    monthly=st.number_input("Monthly charges",0.,500.,70.)
    total=st.number_input("Total charges",0.,50000.,840.)
    contract=st.selectbox("Contract",["Month-to-month","One year","Two year"])
    internet=st.selectbox("Internet",["DSL","Fiber optic","No"])
    support=st.selectbox("Technical support",["Yes","No","No internet service"])
    payment=st.selectbox("Payment",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
    security=st.selectbox("Online security",["Yes","No","No internet service"])
    submit=st.form_submit_button("Predict churn")
if submit:
    result=predict(dict(tenure=tenure,MonthlyCharges=monthly,TotalCharges=total,Contract=contract,InternetService=internet,TechSupport=support,PaymentMethod=payment,OnlineSecurity=security))
    st.metric("Estimated churn probability",f'{result["probability"]:.1%}')
    st.progress(result["probability"])
    st.write("Risk:",result["risk"])
    st.info(result["action"])
