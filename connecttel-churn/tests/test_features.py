import pandas as pd
from src.data import add_features


def test_feature_engineering_creates_expected_features():
    sample = pd.DataFrame([{
        "customerID": "TEST-1", "tenure": 10, "MonthlyCharges": 50.0, "TotalCharges": 500.0,
        "PhoneService": "Yes", "MultipleLines": "No", "OnlineSecurity": "Yes",
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes",
        "StreamingTV": "No", "StreamingMovies": "Yes", "Churn": 0
    }])
    result = add_features(sample)
    assert "customerID" not in result.columns
    assert result.loc[0, "TotalChargesPerTenure"] == 50.0
    assert result.loc[0, "ServiceCount"] == 4
    assert result.loc[0, "TenureGroup"] == "0-12"


def test_loader_converts_blank_total_charges_and_churn(tmp_path):
    from src.data import load_data

    csv_path = tmp_path / "telco.csv"
    pd.DataFrame({
        "customerID": ["A", "B"],
        "tenure": [0, 5],
        "MonthlyCharges": [30.0, 60.0],
        "TotalCharges": [" ", "300.0"],
        "Churn": ["No", "Yes"],
    }).to_csv(csv_path, index=False)
    result = load_data(csv_path, download=False)
    assert result["Churn"].tolist() == [0, 1]
    assert pd.isna(result.loc[0, "TotalCharges"])
