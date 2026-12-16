"""Latih model final (DNN/MLP, 4 fitur) dan simpan ke model.joblib."""
import json
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pipeline_utils import FEATURES, Winsorizer, ZeroToNaN

COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

df = pd.read_csv("pima.csv", header=None, names=COLS)
X, y = df[FEATURES].values, df["Outcome"].values

pipe = Pipeline([
    ("zero", ZeroToNaN()),
    ("winsor", Winsorizer()),
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("smote", SMOTE(k_neighbors=5, random_state=42)),
    ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16, 8), activation="relu",
                          solver="adam", alpha=0.01, learning_rate_init=0.01,
                          early_stopping=True, max_iter=1000, random_state=42)),
])
pipe.fit(X, y)

joblib.dump(pipe, "model.joblib")
meta = {
    "n_train": int(len(df)),
    "ranges": {c: [float(df[c].replace(0, np.nan).min() if c in ("Glucose", "BMI") else df[c].min()),
                   float(df[c].max())] for c in FEATURES},
}
json.dump(meta, open("model_meta.json", "w"), indent=2)
print("Model disimpan. Data latih:", len(df))
print(meta["ranges"])
