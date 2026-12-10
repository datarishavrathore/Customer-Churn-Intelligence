# Customer Churn Intelligence

Telecom churn prediction portfolio project.

## Architecture
```mermaid
flowchart LR
 A[IBM Telco data] --> B[Preprocessing] --> C[Cross-validation] --> D[Best model] --> E[Held-out evaluation] --> F[FastAPI and Streamlit]
```

## Run locally
```bash
pip install -r requirements.txt
python train.py
python -m pytest -q
streamlit run app.py
```
API: `uvicorn api:app --port 8000` (Swagger at /docs). Docker: `docker compose up --build`.

## Methodology
IBM Telco sample data; eight selected features; stratified 80/20 split; fold-local imputation, scaling and encoding; logistic regression, random forest and XGBoost compared using five-fold ROC-AUC. Held-out ROC-AUC, average precision and classification metrics are saved to artifacts/metrics.json. GitHub Actions trains and tests and uploads artifacts.

Risk bands and retention actions are illustrative heuristics; probabilities are not calibrated. This is a portfolio prototype, not a validated production system. SHAP and drift monitoring are future enhancements. No live hosting is configured.
