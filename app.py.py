import streamlit as st
import pandas as pd
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Tamizaje de Riesgo Hepático",
    page_icon="🩺",
    layout="centered"
)

# Cargar el modelo entrenado (cacheado para rendimiento)
@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_hepatico_lr.joblib')

modelo = cargar_modelo()

# Umbral óptimo de Youden obtenido en tu evaluación
UMBRAL_YOUDEN = 0.651

st.title("🩺 Predicción de Riesgo de Enfermedad Hepática")
st.markdown(
    "Herramienta de apoyo basada en **Regresión Logística regularizada** "
    "(`PowerTransformer` + L1/ElasticNet). *ROC-AUC en CV 5×10: 0.743 ± 0.038.*"
)

st.divider()

# Formulario de entrada de parámetros clínicos
with st.form("form_hepatico"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Edad (años)", min_value=1, max_value=120, value=45)
        gender = st.selectbox("Sexo", options=[("Masculino", 1), ("Femenino", 0)], format_func=lambda x: x[0])[1]
        total_bilirubin = st.number_input("Bilirrubina Total (mg/dL)", min_value=0.0, value=1.0, step=0.1)
        direct_bilirubin = st.number_input("Bilirrubina Directa (mg/dL)", min_value=0.0, value=0.3, step=0.1)
        alkaline_phosphotase = st.number_input("Fosfatasa Alcalina (U/L)", min_value=0.0, value=200.0, step=5.0)

    with col2:
        alt = st.number_input("ALT / TGP (U/L)", min_value=0.0, value=35.0, step=1.0)
        ast = st.number_input("AST / TGO (U/L)", min_value=0.0, value=40.0, step=1.0)
        total_proteins = st.number_input("Proteínas Totales (g/dL)", min_value=0.0, value=6.6, step=0.1)
        albumin = st.number_input("Albúmina (g/dL)", min_value=0.0, value=3.1, step=0.1)
        ag_ratio = st.number_input("Relación Albúmina/Globulina (A/G)", min_value=0.0, value=0.93, step=0.01)

    umbral = st.slider(
        "Umbral de decisión (por defecto: Youden = 0.651)",
        min_value=0.10, max_value=0.90, value=UMBRAL_YOUDEN, step=0.01
    )

    submit = st.form_submit_button("Evaluar riesgo", use_container_width=True)

if submit:
    # Mantener exactamente el mismo orden y nombres de columnas del entrenamiento
    datos = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Total_Bilirubin': total_bilirubin,
        'Direct_Bilirubin': direct_bilirubin,
        'Alkaline_Phosphotase': alkaline_phosphotase,
        'Alamine_Aminotransferase': alt,
        'Aspartate_Aminotransferase': ast,
        'Total_Proteins': total_proteins,
        'Albumin': albumin,
        'Albumin_and_Globulin_Ratio': ag_ratio
    }])

    prob = modelo.predict_proba(datos)[0, 1]
    pred = int(prob >= umbral)

    st.divider()
    st.subheader("Resultado")
    st.metric("Probabilidad estimada de enfermedad hepática", f"{prob*100:.1f}%")

    if pred == 1:
        st.error(f"**Riesgo elevado** (≥ {umbral:.3f}). Se sugiere evaluación clínica y estudios complementarios.")
    else:
        st.success(f"**Riesgo bajo** (< {umbral:.3f}). Interpretar siempre en conjunto con la clínica.")

    st.caption(
        "Aviso: Este modelo es una herramienta demostrativa de apoyo y no reemplaza "
        "el criterio ni el diagnóstico médico."
    )