# CodeAlpha Credit Scoring Model

An educational machine-learning project that demonstrates binary classification using synthetic financial-style data.

## Important limitation
This project uses **synthetic demonstration data**, not real customer records. It is for learning only and must not be used to approve, reject, rank, or make decisions about real people. Real credit decisions require legally compliant data, fairness testing, explainability, security, and human oversight.

## Features
- Creates a reproducible synthetic dataset with income, debt, payment history, credit utilization, and account age.
- Compares Logistic Regression, Decision Tree, and Random Forest.
- Reports accuracy, precision, recall, F1-score, and ROC-AUC.
- Saves the best demo model and displays results in Streamlit.

## Setup (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py` is unavailable, use:
```powershell
python -m venv .venv
```

## 1. Generate the demonstration dataset
```powershell
python src\generate_data.py
```

## 2. Train and evaluate the models
```powershell
python src\train.py
```

## 3. Run the Streamlit dashboard
```powershell
streamlit run app.py
```

The dashboard uses the saved model and lets you explore example inputs. All outputs are educational demonstrations only.
