# ConnectTel — Predictive Customer Churn AI

Beginner-friendly end-to-end telecom churn classification using Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, SHAP and Streamlit.

## Project structure

```text
connecttel-churn/
├── data/raw/                 # Telco CSV (downloaded automatically; not committed)
├── data/processed/           # Reserved for cleaned exports
├── notebooks/                # End-to-end project notebook
├── src/                      # Data loading, training and explainability
├── models/                   # Saved trained pipeline
├── dashboard/                # Streamlit application
├── reports/                  # Metrics, plots and business insight report
├── tests/                    # Basic automated tests
├── requirements.txt
└── README.md
```

## 1. Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Dataset

The project uses the IBM Telco Customer Churn CSV (commonly distributed as `WA_Fn-UseC_-Telco-Customer-Churn.csv`). On the first training run, the loader attempts to download the public CSV into `data/raw/telco_customer_churn.csv`. If your environment has no internet access, download the dataset manually and save it at that exact path. The project does not generate substitute customer data or fake metrics.

## 3. Train and evaluate

Run these commands from the project root:

```bash
python -m src.train
python -m src.explain
```

Training uses a stratified train/test split, 5-fold stratified cross-validation, class weighting for Logistic Regression and Random Forest, and `scale_pos_weight` for XGBoost. A small GridSearchCV tunes Random Forest depth and leaf size. The best model is selected by held-out ROC-AUC and saved as `models/best_churn_model.joblib`.

Outputs are saved in `reports/`: model comparison, confusion matrix, ROC coordinates and classification report. SHAP summary output is saved as `reports/shap_summary.png`.

## 4. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Fill in the customer details and select **Predict churn risk**. Risk bands are Low (<30%), Medium (30–60%) and High (≥60%). They are simple operational defaults and should be reviewed against business capacity and validation data.

## 5. Run tests

```bash
python -m pytest -q
```

## 6. Notebook

Open `notebooks/connecttel_churn_analysis.ipynb` in Jupyter and run cells from top to bottom. It covers problem framing, data quality, EDA, two requested hypothesis comparisons, feature engineering, preprocessing, model comparison, metrics, ROC/confusion matrix, SHAP and business recommendations.

## Notes and limitations

- Metrics are produced only after the real Telco CSV is available and models have been trained.
- XGBoost and SHAP are included as required dependencies; SHAP may take longer on slower laptops.
- The dashboard uses a fixed 0.5 classification threshold for the model's class prediction and separate probability bands for risk communication.
- SHAP values explain model behavior, not causal drivers. Retention recommendations must be tested before rollout.
- No paid API or service is used.
