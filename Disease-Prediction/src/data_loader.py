from sklearn.datasets import load_breast_cancer
import pandas as pd


def load_dataset():
    """Load the built-in Wisconsin Diagnostic Breast Cancer dataset."""
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()

    # sklearn's original target: 0 = malignant, 1 = benign.
    # Keep the original labels and provide readable names in the app.
    return X, y, list(dataset.target_names), dataset.DESCR
