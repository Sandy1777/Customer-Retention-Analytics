\# Customer Engagement \& Product Utilization Analytics for Retention Strategy



\## Project Overview



This project uses data analytics and machine learning to understand customer behaviour, identify churn patterns, and support data-driven customer retention strategies in the banking industry.



It combines exploratory data analysis, customer segmentation insights, machine learning classification, and an interactive Streamlit dashboard.



\## Business Objectives



\- Identify customers at risk of leaving the bank.

\- Analyse customer engagement and product utilization.

\- Understand churn patterns across geography, age, and customer characteristics.

\- Develop a machine learning model to estimate churn probability.

\- Support proactive customer retention strategies.



\## Dataset



\- Total records: 10,000 customers

\- Features: 14 original columns

\- Target variable: `Exited`

\- Retained customers: 7,963

\- Exited customers: 2,037

\- Overall churn rate: 20.37%



\## Key Analytical Findings



\- Inactive customers show a higher churn rate than active customers.

\- Customers aged 40–60 demonstrate higher churn rates than younger groups.

\- Germany has a higher observed churn rate than France and Spain.

\- Customers with certain product counts demonstrate different churn patterns.

\- Customer engagement and product utilization are important areas for retention analysis.



\## Machine Learning



Two classification algorithms were evaluated:



1\. Logistic Regression

2\. Random Forest Classifier



\### Model Performance



| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |

|---|---:|---:|---:|---:|---:|

| Random Forest | 81.90% | 54.24% | 70.76% | 61.41% | 85.97% |

| Logistic Regression | 71.35% | 38.72% | 70.02% | 49.87% | 77.72% |



\*\*Selected model:\*\* Random Forest



The Random Forest model achieved the highest ROC-AUC score on the held-out test dataset.



\## Interactive Dashboard



The Streamlit application includes:



\- Executive Overview

\- Customer Engagement Analysis

\- Product Utilization Analysis

\- Geographic Insights

\- Individual Customer Churn Prediction

\- Retention Priority List



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- XGBoost

\- Plotly

\- Streamlit

\- Joblib



\## Project Structure



```text

Customer\_Retention\_Analytics/

│

├── app.py

├── requirements.txt

├── README.md

│

├── data/

│   └── European\_Bank.csv

│

├── models/

│   └── best\_churn\_model.joblib

│

├── notebooks/

│

├── outputs/

│   ├── data\_quality.csv

│   ├── executive\_summary.txt

│   ├── model\_comparison.csv

│   └── other analytical outputs

│

└── src/

&#x20;   ├── data\_analysis.py

&#x20;   └── train\_model.py

```



\## Installation and Execution



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd Customer\_Retention\_Analytics

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment



Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Run the dashboard



```bash

streamlit run app.py

```



\## Important Notes



\- Churn predictions are estimates and not guarantees of future customer behaviour.

\- Model evaluation results are based on a held-out test dataset.

\- Observed relationships in the data do not establish causation.

\- The retention priority list is a screening tool, not a substitute for predictive risk assessment.



\## Project Outcome



This project demonstrates how data analytics and machine learning can transform customer data into actionable retention insights, helping businesses identify churn patterns and make informed customer engagement decisions.



\---



\*\*Developed as a Customer Retention Analytics and Machine Learning Project.\*\*

