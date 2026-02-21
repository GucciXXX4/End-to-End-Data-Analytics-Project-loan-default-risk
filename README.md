💳 Loan Default Risk Predictor
Machine Learning End-to-End Project

Author: Dimitris Gkoutzouvelidis

📌 Project Overview

This project is an end-to-end Machine Learning application that predicts the probability of loan default (bad credit risk) based on applicant financial and demographic information.

The system was trained using the German Credit dataset and deployed as an interactive Streamlit web application where users can simulate loan applications and see real-time risk predictions.

This project demonstrates:

Full ML pipeline development

Feature engineering & preprocessing

Model training & evaluation

Probability-based decision policy

Deployment with Streamlit

Real-world fintech logic integration

🎯 Business Problem

Financial institutions must evaluate whether a loan applicant is likely to default.

Poor risk assessment can lead to:

High financial losses

Poor portfolio quality

Regulatory issues

This system helps simulate a credit risk decision process using Machine Learning.

📊 Dataset

German Credit Risk Dataset

Contains:

Applicant financial information

Credit history

Loan details

Demographic data

Target variable: credit_risk

Target meaning:

1 → Good credit

2 → Bad credit (default)

Converted to:

0 → Good

1 → Default

⚙️ Machine Learning Pipeline
1️⃣ Data Processing

Handling categorical variables

One-hot encoding

Numeric scaling

Feature validation

2️⃣ Model Used

Random Forest Classifier

Why Random Forest?

Handles categorical + numeric data well

Captures nonlinear relationships

Robust to noise

Strong performance on structured financial data

3️⃣ Evaluation Metrics

Accuracy

ROC-AUC

Confusion Matrix

Default probability estimation

🧮 Decision Logic

The model outputs a default probability.

Decision bands:

✅ APPROVE → Risk ≤ 0.20

🟡 MANUAL REVIEW → 0.20 < Risk < 0.50

❌ REJECT → Risk ≥ 0.50

Thresholds are adjustable (educational mode).

🌐 Streamlit Application

The web application allows users to:

Enter applicant details

Adjust advanced risk settings

View predicted default probability

See automated decision result

Understand field explanations

Explore how financial features affect risk

📂 Project Structure

loan-default-risk/
│
├── loan_default.py          # Training & prediction script
├── app.py                   # Streamlit web app
├── requirements.txt         # Project dependencies
├── .gitignore               # Ignored files
├── artifacts/
│   └── loan_default_model.joblib
└── README.md

🚀 How To Run The Project

1️⃣ Install dependencies

pip install -r requirements.txt

2️⃣ Train the model

python loan_default.py train

3️⃣ Launch the web app

streamlit run app.py

🔍 Example Output

The app provides:

Default risk probability (e.g., 0.615)

Visual progress bar

Approval / Review / Reject decision

Educational explanation

🏦 Real-World Application

This type of model can be used in:

Banks

Fintech companies

Credit scoring systems

Loan pre-screening tools

Risk analytics dashboards

⚠️ Disclaimer

This project is for educational purposes only.
Real-world lending decisions require:

Income verification

Debt-to-income ratio analysis

Regulatory compliance

Fraud detection

Additional risk models

📈 Future Improvements

Add income and debt-to-income ratio features

Implement SHAP explainability

Use XGBoost or Gradient Boosting

Deploy to cloud (AWS / Render / Streamlit Cloud)

Add database storage

Add model monitoring

Add fairness / bias analysis

🙏 Thank You

Thank you for reviewing this project.

Dimitris Gkoutzouvelidis
Machine Learning & Data Analytics