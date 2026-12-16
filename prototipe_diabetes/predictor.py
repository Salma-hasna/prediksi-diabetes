"""Logika prediksi (dipisah dari UI agar bisa diuji)."""
import joblib
import numpy as np

THRESHOLD = 0.5
_model = None


def load_model(path="model.joblib"):
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model


def predict(pregnancies, glucose, bmi, age, model=None):
    """Kembalikan (probabilitas diabetes, label 0/1)."""
    model = model or load_model()
    x = np.array([[pregnancies, glucose, bmi, age]], dtype=float)
    p = float(model.predict_proba(x)[0, 1])
    return p, int(p >= THRESHOLD)
