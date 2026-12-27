# Customer Churn Prediction

**Question:** Who is likely to leave, and whom should we contact first?

**Data:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Findings
- Month-to-month customers: 43% churn, compared with 3% on two-year contracts.
- First 12 months: 47% churn, compared with 10% after 4 years.

## Model
Logistic regression (chosen over random forest, which scored about the same).
Test ROC-AUC 0.842, recall 61.5%, precision 54.4%.

## Output
`at_risk_customers.csv` ranks 897 customers by expected gain.
Offer cost, save rate, months kept and margin are assumed values.

## Limits
These are patterns, not proven causes. The offers have not been tested.

## How to run
1. Download the dataset and save it as `data/telco.csv`.
2. `pip install -r requirements.txt`
3. `python churn.py`
