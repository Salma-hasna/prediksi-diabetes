"""Uji fungsional dan kesesuaian web vs model notebook."""
import numpy as np
import pandas as pd
import joblib

from pipeline_utils import FEATURES
from predictor import predict

COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
df = pd.read_csv("pima.csv", header=None, names=COLS)
model = joblib.load("model.joblib")  # model "notebook"


def test_752_rows_match():
    d = df[(df.Glucose > 0) & (df.BMI > 0)]
    n = len(d)
    X = d[FEATURES].values
    ref = model.predict_proba(X)[:, 1]          # batch, seperti di notebook
    web = np.array([predict(*r)[0] for r in X])  # baris demi baris, seperti di web
    assert np.allclose(ref, web, atol=1e-12)
    assert ((ref >= 0.5).astype(int) == np.array([predict(*r)[1] for r in X])).all()
    print(f"[OK] {n} baris: probabilitas web = model notebook (maks selisih "
          f"{np.abs(ref - web).max():.2e})")


def test_probability_valid():
    for row in [(0, 44, 18.2, 21), (17, 199, 67.1, 81), (1, 85, 26.6, 31)]:
        p, lab = predict(*row)
        assert 0.0 <= p <= 1.0 and lab in (0, 1)
    print("[OK] probabilitas dalam [0,1], label 0/1")


def test_monotonic_glucose():
    ps = [predict(2, g, 30, 35)[0] for g in (70, 100, 130, 160, 190)]
    assert ps[-1] > ps[0]
    print("[OK] glukosa lebih tinggi -> risiko lebih tinggi:", [round(x, 2) for x in ps])


def test_extreme_inputs_no_crash():
    for row in [(0, 1, 10, 18), (20, 300, 70, 100)]:
        p, _ = predict(*row)
        assert np.isfinite(p)
    print("[OK] input ekstrem tidak menyebabkan error")


if __name__ == "__main__":
    test_752_rows_match(); test_probability_valid()
    test_monotonic_glucose(); test_extreme_inputs_no_crash()
    print("SEMUA UJI LOLOS")
