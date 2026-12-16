import streamlit as st

from predictor import predict

st.set_page_config(page_title="Prediksi Diabetes | Prototipe Penelitian",
                   page_icon="🩺", layout="centered")

T = {
    "id": {
        "title": "Sistem Prediksi Diabetes",
        "sub": "Prototipe penelitian berbasis machine learning (DNN, dataset Pima Indians Diabetes)",
        "warn": "**Prototipe penelitian, bukan alat diagnosis.** Model dilatih hanya pada data "
                "perempuan keturunan Indian Pima (usia ≥ 21 tahun, 768 data), sehingga belum "
                "dapat digeneralisasi ke laki-laki maupun populasi Indonesia. Hasil tidak "
                "menggantikan pemeriksaan dokter.",
        "preg": "Jumlah kehamilan", "preg_h": "Berapa kali pernah hamil",
        "gluc": "Glukosa plasma (mg/dL)", "gluc_h": "Kadar glukosa plasma, uji toleransi glukosa oral",
        "bmi": "BMI (kg/m²)", "bmi_h": "Indeks massa tubuh",
        "age": "Usia (tahun)", "age_h": "Rentang data latih: 21–81 tahun",
        "btn": "Prediksi", "res": "Hasil skrining",
        "prob": "Probabilitas diabetes",
        "pos": "Berisiko diabetes. Disarankan pemeriksaan lanjutan.",
        "neg": "Risiko rendah menurut model. Tetap jaga pola hidup sehat.",
        "range": "Nilai di luar rentang data latih (Glukosa 44–199, BMI 18,2–67,1, Usia 21–81). "
                 "Hasil kurang dapat diandalkan.",
        "foot": "Model: MLP 32-16-8, 4 fitur (Pregnancies, Glucose, BMI, Age), SMOTE pada data latih. "
                "Ambang keputusan 0,5.",
    },
    "en": {
        "title": "Diabetes Prediction System",
        "sub": "Machine learning research prototype (DNN, Pima Indians Diabetes dataset)",
        "warn": "**Research prototype, not a diagnostic tool.** The model was trained only on "
                "women of Pima Indian heritage (aged 21+, 768 records), so it cannot yet be "
                "generalized to men or the Indonesian population. Results do not replace a "
                "medical examination.",
        "preg": "Number of pregnancies", "preg_h": "How many times pregnant",
        "gluc": "Plasma glucose (mg/dL)", "gluc_h": "Plasma glucose, oral glucose tolerance test",
        "bmi": "BMI (kg/m²)", "bmi_h": "Body mass index",
        "age": "Age (years)", "age_h": "Training data range: 21–81 years",
        "btn": "Predict", "res": "Screening result",
        "prob": "Diabetes probability",
        "pos": "At risk of diabetes. Further examination is recommended.",
        "neg": "Low risk according to the model. Keep a healthy lifestyle.",
        "range": "Value outside the training range (Glucose 44–199, BMI 18.2–67.1, Age 21–81). "
                 "The result is less reliable.",
        "foot": "Model: MLP 32-16-8, 4 features (Pregnancies, Glucose, BMI, Age), SMOTE on training data. "
                "Decision threshold 0.5.",
    },
}

lang = st.radio("Bahasa / Language", ["id", "en"], horizontal=True,
                format_func=lambda x: "Indonesia" if x == "id" else "English")
t = T[lang]

st.title(t["title"])
st.caption(t["sub"])
st.warning(t["warn"], icon="⚠️")

with st.form("f"):
    c1, c2 = st.columns(2)
    preg = c1.number_input(t["preg"], 0, 20, 1, 1, help=t["preg_h"])
    gluc = c2.number_input(t["gluc"], 1.0, 300.0, 110.0, 1.0, help=t["gluc_h"])
    bmi = c1.number_input(t["bmi"], 10.0, 70.0, 27.0, 0.1, help=t["bmi_h"])
    age = c2.number_input(t["age"], 18, 100, 30, 1, help=t["age_h"])
    go = st.form_submit_button(t["btn"], type="primary", use_container_width=True)

if go:
    p, label = predict(preg, gluc, bmi, age)
    st.subheader(t["res"])
    st.metric(t["prob"], f"{p*100:.1f}%")
    st.progress(min(max(p, 0.0), 1.0))
    (st.error if label else st.success)(t["pos"] if label else t["neg"])
    if not (44 <= gluc <= 199 and 18.2 <= bmi <= 67.1 and 21 <= age <= 81):
        st.info(t["range"])

st.divider()
st.caption(t["foot"])
