# Customer Churn Intelligence

End-to-end telecom churn prediction and retention analytics.

## Quick start

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

API: `uvicorn api:app --port 8000`. Docker: `docker compose up --build`.

Training uses the IBM Telco sample dataset from the IBM GitHub repository. Model selection uses stratified cross-validation; final metrics are computed on a held-out test set. Retention recommendations are heuristics, not causal estimates.
