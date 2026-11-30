from pathlib import Path
import urllib.request
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco_customer_churn.csv"


def load_data(path=DEFAULT_DATA, download=True):
    """Load the Telco dataset; download the public CSV when it is not present."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and download:
        try:
            urllib.request.urlretrieve(DATA_URL, path)
        except Exception as exc:
            raise FileNotFoundError(
                f"Dataset not found at {path} and automatic download failed ({exc}). "
                "Download the Telco Customer Churn CSV and save it as "
                f"{path.name} in {path.parent}."
            ) from exc
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    required = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
    df["Churn"] = df["Churn"].astype(str).str.strip().map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["Churn"]).copy()
    return df


def add_features(df):
    """Create simple, explainable customer-level features."""
    data = df.copy()
    data["TotalChargesPerTenure"] = data["TotalCharges"] / data["tenure"].replace(0, 1)
    data["TotalChargesPerTenure"] = data["TotalChargesPerTenure"].fillna(data["MonthlyCharges"])
    service_columns = [c for c in ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] if c in data.columns]
    data["ServiceCount"] = data[service_columns].apply(
        lambda row: sum(value == "Yes" for value in row), axis=1
    )
    data["TenureGroup"] = pd.cut(data["tenure"], bins=[-1, 12, 24, 48, 72],
                                  labels=["0-12", "13-24", "25-48", "49-72"])
    data = data.drop(columns=["customerID"], errors="ignore")
    return data
