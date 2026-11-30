# ConnectTel — Business Insight Report

## Purpose
Use customer-level churn probabilities to prioritize retention outreach. The model is a decision-support tool; it does not prove why an individual customer will leave.

## How to interpret the results
After training, inspect `model_comparison.csv`, `confusion_matrix.csv`, `roc_curve.csv`, `classification_report.txt`, and `shap_summary.png`. Use the test-set ROC-AUC to compare ranking quality, then inspect precision and recall at the chosen threshold. A high-recall strategy catches more likely churners but may contact more customers who would have stayed.

## Retention actions to consider
- Month-to-month customers: offer a transparent annual-plan incentive when the economics make sense.
- Customers with high monthly charges: review plan fit and explain lower-cost alternatives.
- Customers reporting support or service gaps: prioritize a service-quality check before sending a discount.
- Customers with short tenure: strengthen onboarding and proactively explain billing and included services.

## Important limitation
Do not state that a feature is the cause of churn based on feature importance or SHAP alone. SHAP describes how the trained model uses features; it does not establish causation. Validate retention campaigns with controlled experiments and monitor save rate, offer cost, and customer lifetime value.
