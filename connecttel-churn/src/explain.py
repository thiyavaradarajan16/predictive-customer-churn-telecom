from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import shap
from src.data import load_data, add_features

ROOT = Path(__file__).resolve().parents[1]


def create_shap_summary(sample_size=150):
    model = joblib.load(ROOT / "models" / "best_churn_model.joblib")
    df = add_features(load_data())
    X = df.drop(columns=["Churn", "TotalCharges"], errors="ignore").sample(
        min(sample_size, len(df)), random_state=42
    )
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    transformed = preprocessor.transform(X)
    names = preprocessor.get_feature_names_out()
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    # TreeExplainer supports tree models; KernelExplainer is a small-sample fallback.
    try:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[-1]
        if getattr(values, "ndim", 0) == 3:
            values = values[:, :, -1]
    except Exception:
        background = transformed[:min(30, len(transformed))]
        explainer = shap.KernelExplainer(estimator.predict_proba, background)
        values = explainer.shap_values(transformed[:min(50, len(transformed))], nsamples=100)
        if isinstance(values, list):
            values = values[-1]
        transformed = transformed[:len(values)]
    plt.figure()
    shap.summary_plot(values, transformed, feature_names=names, show=False, max_display=15)
    output = ROOT / "reports" / "shap_summary.png"
    output.parent.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(output, dpi=160, bbox_inches="tight")
    plt.close()
    return output


if __name__ == "__main__":
    print(f"Saved SHAP plot: {create_shap_summary()}")
