"""Komponen pipeline model prediksi diabetes (4 fitur)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = ["Pregnancies", "Glucose", "BMI", "Age"]
ZERO_AS_MISSING = ["Glucose", "BMI"]  # nol tidak masuk akal secara medis


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Ubah nilai nol pada Glucose dan BMI menjadi NaN."""

    def __init__(self, columns_idx=(1, 2)):
        self.columns_idx = columns_idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for j in self.columns_idx:
            X[X[:, j] == 0, j] = np.nan
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Batasi pencilan ke [Q1 - 1.5 IQR, Q3 + 1.5 IQR] dari data latih."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
