import argparse, json
from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from xgboost import XGBClassifier

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["Contract", "InternetService", "TechSupport", "PaymentMethod", "OnlineSecurity"]
FEATURES = NUM + CAT

def train(source=URL):
    df = pd.read_csv(source).drop_duplicates(subset="customerID")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if not set(df.Churn.unique()) <= {"Yes", "No"}:
        raise ValueError("Invalid target")
    X, y = df[FEATURES], df.Churn.eq("Yes").astype(int)
    a,b,c,d = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep = ColumnTransformer([
        ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUM),
        ("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore",sparse_output=False)),CAT)])
    candidates = {"logistic":LogisticRegression(max_iter=1000,class_weight="balanced"),
        "forest":RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",n_jobs=2),
        "xgboost":XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,random_state=42,n_jobs=2)}
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    scores = {k:float(cross_val_score(make_pipeline(prep,m),a,c,cv=cv,scoring="roc_auc").mean()) for k,m in candidates.items()}
    winner = max(scores,key=scores.get)
    model = make_pipeline(prep,candidates[winner]).fit(a,c)
    p = model.predict_proba(b)[:,1]
    metrics = {"model":winner,"cv_auc":scores,"test_auc":roc_auc_score(d,p),"test_average_precision":average_precision_score(d,p),"report":classification_report(d,p>=.5,output_dict=True,zero_division=0),"rows":len(df),"churn_rate":float(y.mean())}
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(model,"artifacts/model.joblib")
    Path("artifacts/metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default=URL)
    train(parser.parse_args().data)
