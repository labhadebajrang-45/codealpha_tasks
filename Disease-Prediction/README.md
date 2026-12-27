# CodeAlpha - Disease Prediction from Medical Data

An educational machine-learning project that compares classification models on the Wisconsin Diagnostic Breast Cancer dataset included with scikit-learn.

## Important medical safety notice
This project is for learning and demonstration only. It is **not a medical diagnostic tool** and must not be used to diagnose, screen, treat, or make healthcare decisions. Model outputs are not medical advice.

## Models
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- XGBoost (included when the optional `xgboost` package is installed)

## Dataset
The project uses the Wisconsin Diagnostic Breast Cancer dataset available through `sklearn.datasets.load_breast_cancer`. It is loaded automatically; no manual dataset download is needed.

The target labels are the dataset's benign/malignant categories. The app displays the dataset's label names and model metrics.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and compare models
```powershell
python src\train.py
```

This creates:
- `models/best_model.joblib`
- `models/model_metadata.json`
- `reports/model_comparison.csv`

## Run the Streamlit app
```powershell
streamlit run app.py
```

## Project structure
```text
CodeAlpha-Disease-Prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── train.py
├── models/
│   └── .gitkeep
└── reports/
    └── .gitkeep
```

## Evaluation
The training script reports accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix for each model. A stratified train/test split is used.

## Limitations
- This is a small educational demonstration using one public benchmark dataset.
- The dataset is not a representative sample of every population or clinical setting.
- Performance metrics do not establish clinical safety or usefulness.
- Do not enter real patient information into this project.
