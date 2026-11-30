from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, roc_curve)
from xgboost import XGBClassifier
from src.data import load_data, add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)])


def train_models(data_path=None, tune=True):
    df = load_data(data_path) if data_path else load_data()
    data = add_features(df)
    X = data.drop(columns=["Churn", "TotalCharges"], errors="ignore")
    y = data["Churn"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    preprocessor = build_preprocessor(X_train)
    positive = max(int(y_train.sum()), 1)
    negative = int((y_train == 0).sum())
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample",
                                                  random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                                  subsample=0.9, colsample_bytree=0.9,
                                  scale_pos_weight=negative / positive, eval_metric="logloss",
                                  random_state=42, n_jobs=4)
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        if tune and name == "Random Forest":
            search = GridSearchCV(pipe, {"model__max_depth": [None, 10],
                                         "model__min_samples_leaf": [1, 3]},
                                  scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            cv_auc = float(search.best_score_)
        elif tune and name == "XGBoost":
            search = GridSearchCV(pipe, {"model__max_depth": [3, 4],
                                         "model__learning_rate": [0.05, 0.1]},
                                  scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            cv_auc = float(search.best_score_)
        else:
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_auc = float(np.mean(cv_scores))
            pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        row = {"model": name, "cv_roc_auc": cv_auc,
               "accuracy": float(accuracy_score(y_test, predictions)),
               "precision": float(precision_score(y_test, predictions, zero_division=0)),
               "recall": float(recall_score(y_test, predictions, zero_division=0)),
               "f1": float(f1_score(y_test, predictions, zero_division=0)),
               "roc_auc": float(roc_auc_score(y_test, probabilities))}
        results.append(row)
        fitted[name] = pipe
    metrics = pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False)
    best_name = str(metrics.iloc[0]["model"])
    best_model = fitted[best_name]
    best_prob = best_model.predict_proba(X_test)[:, 1]
    best_pred = (best_prob >= 0.5).astype(int)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_churn_model.joblib")
    joblib.dump({"model_name": best_name, "feature_columns": X.columns.tolist()}, MODEL_DIR / "model_metadata.joblib")
    metrics.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, best_pred), index=["Actual No", "Actual Yes"],
                 columns=["Predicted No", "Predicted Yes"]).to_csv(REPORT_DIR / "confusion_matrix.csv")
    fpr, tpr, _ = roc_curve(y_test, best_prob)
    pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}).to_csv(REPORT_DIR / "roc_curve.csv", index=False)
    with open(REPORT_DIR / "classification_report.txt", "w") as file:
        file.write(f"Selected model: {best_name}\n\n")
        file.write(classification_report(y_test, best_pred, zero_division=0))
    return metrics, best_name, best_model, X_test, y_test


if __name__ == "__main__":
    table, name, _, _, _ = train_models()
    print(table.to_string(index=False))
    print(f"\nSaved best model: {name}")
