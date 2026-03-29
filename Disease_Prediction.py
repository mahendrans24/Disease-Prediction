import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = "models"

# ── Exact feature orders from trained scalers ─────────────────────────────────
FEATURES_PARKINSONS = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
    'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP',
    'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
    'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
    'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
]

FEATURES_KIDNEY = [
    'age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba',
    'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc',
    'htn', 'dm', 'cad', 'appet', 'pe', 'ane'
]

FEATURES_LIVER = [
    'Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin',
    'Alkaline_Phosphotase', 'Alamine_Aminotransferase',
    'Aspartate_Aminotransferase', 'Total_Protiens',
    'Albumin', 'Albumin_and_Globulin_Ratio'
]


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(slug):
    model_path  = os.path.join(MODELS_DIR, f"{slug}_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{slug}_scaler.pkl")
    if not os.path.exists(model_path):
        return None, None
    with open(model_path,  "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


# ── Predict ───────────────────────────────────────────────────────────────────
def predict(slug, input_dict, feature_order):
    model, scaler = load_model(slug)
    if model is None:
        st.error(f"Model not found! Make sure {slug}_model.pkl is in the models/ folder.")
        return None, None
    df    = pd.DataFrame([input_dict])[feature_order]
    X     = scaler.transform(df)
    pred  = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    return pred, proba


# ── Risk level ────────────────────────────────────────────────────────────────
def risk_level(proba):
    if proba < 0.30:
        return "🟢 Low Risk"
    elif proba < 0.60:
        return "🟡 Moderate Risk"
    elif proba < 0.80:
        return "🟠 High Risk"
    else:
        return "🔴 Critical Risk"


# ── Gauge chart ───────────────────────────────────────────────────────────────
def gauge_chart(proba):
    fig, ax = plt.subplots(figsize=(4, 2.5),
                           subplot_kw={"aspect": "equal"})
    ax.axis("off")
    theta = np.linspace(np.pi, 0, 300)
    x, y  = np.cos(theta), np.sin(theta)
    ax.fill_between(x, 0, y, color="#f0f0f0", zorder=0)
    zones = [(0.30, "#21c354"), (0.60, "#ffa500"),
             (0.80, "#ff6b35"), (1.00, "#ff4b4b")]
    prev = 0
    for cutoff, color in zones:
        s = int(prev * 300)
        e = int(min(proba, cutoff) * 300)
        if e > s:
            ax.fill_between(x[s:e], 0, y[s:e], color=color, zorder=1, alpha=0.9)
        if proba <= cutoff:
            break
        prev = cutoff
    angle = np.pi - proba * np.pi
    ax.annotate("",
                xy=(0.62 * np.cos(angle), 0.62 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="black",
                                lw=2, mutation_scale=14))
    ax.plot(0, 0, "o", color="black", markersize=6, zorder=5)
    ax.text(0, -0.18, f"{proba*100:.1f}%",
            ha="center", va="top", fontsize=14, fontweight="bold")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.4, 1.1)
    fig.tight_layout()
    return fig


# ── Feature bar chart ─────────────────────────────────────────────────────────
def feature_bar_chart(labels, values, title):
    fig, ax = plt.subplots(figsize=(5, 3))
    y    = np.arange(len(labels))
    bars = ax.barh(y, values, color="#4f8ef7", alpha=0.85, height=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1.2)
    ax.set_title(title, fontsize=10, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(val + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


# ── Show result ───────────────────────────────────────────────────────────────
def show_result(pred, proba, disease):
    rl = risk_level(proba)
    advice = {
        ("Parkinson's", 1): "Vocal irregularities detected. Neurology consultation recommended.",
        ("Parkinson's", 0): "Vocal features within normal range. Continue routine check-ups.",
        ("Kidney",      1): "CKD indicators present. Nephrology referral strongly advised.",
        ("Kidney",      0): "No significant CKD markers. Stay hydrated and monitor regularly.",
        ("Liver",       1): "Elevated liver enzymes detected. Gastroenterology consult advised.",
        ("Liver",       0): "Liver biomarkers within range. Avoid alcohol, eat a balanced diet.",
    }.get((disease, pred), "Consult a qualified medical professional.")

    st.divider()
    col_result, col_gauge = st.columns([2, 1])

    with col_result:
        if pred == 1:
            st.error(f"⚠️ Positive — {disease} Disease Detected")
        else:
            st.success(f"✅ Negative — No {disease} Disease Detected")
        st.metric(label="Probability", value=f"{proba*100:.1f}%")
        st.metric(label="Risk Level",  value=rl)
        st.info(f"💡 {advice}")
        st.caption("Model used: Random Forest")

    with col_gauge:
        st.write("**Risk Gauge**")
        st.pyplot(gauge_chart(proba), use_container_width=True)

    st.divider()


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🏥 MediPredict")
    st.caption("AI-powered Disease Detection")
    st.divider()

    st.subheader("Select Disease")
    disease = st.radio(
        "Choose:",
        ["Parkinson's Disease", "Kidney Disease", "Liver Disease"],
        label_visibility="collapsed"
    )
    st.divider()

    st.subheader("Model Accuracy")
    st.write("Parkinson's Disease")
    st.progress(0.9487)
    st.caption("94.87% — Random Forest")
    st.write("Kidney Disease")
    st.progress(1.0)
    st.caption("100% — Random Forest")
    st.write("Liver Disease")
    st.progress(0.8323)
    st.caption("83.23% — Random Forest")
    st.divider()

    st.subheader("Navigation")
    page = st.radio(
        "Go to:",
        ["Predict", "Patient History", "Model Reports", "About"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("⚠️ For educational use only. Not medical advice.")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN HEADER
# ════════════════════════════════════════════════════════════════════════════
st.title("🏥 Multiple Disease Prediction System")
st.caption("Enter patient test values and click Predict to analyse risk.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Predictions", "1,284", "+12 today")
col2.metric("Positive Cases",    "347",   "27% of total")
col3.metric("Avg Confidence",    "91.4%", "across all models")
col4.metric("Best Algorithm",    "Random Forest")
st.divider()


# ════════════════════════════════════════════════════════════════════════════
#  PREDICT PAGE
# ════════════════════════════════════════════════════════════════════════════
if page == "Predict":

    # ── PARKINSON'S ──────────────────────────────────────────────────────────
    if disease == "Parkinson's Disease":
        st.subheader("🧠 Parkinson's Disease Prediction")
        st.caption("22 acoustic features from voice recordings.")

        c1, c2, c3 = st.columns(3)
        fo   = c1.number_input("MDVP:Fo(Hz)",        50.0, 300.0, 119.992, format="%.3f")
        fhi  = c2.number_input("MDVP:Fhi(Hz)",       50.0, 600.0, 157.302, format="%.3f")
        flo  = c3.number_input("MDVP:Flo(Hz)",       30.0, 300.0,  74.997, format="%.3f")
        jit  = c1.number_input("MDVP:Jitter(%)",      0.0,   0.1, 0.00784, format="%.5f")
        jabs = c2.number_input("MDVP:Jitter(Abs)",    0.0, 0.001, 0.00007, format="%.6f")
        rap  = c3.number_input("MDVP:RAP",            0.0,  0.05, 0.00331, format="%.5f")
        ppq  = c1.number_input("MDVP:PPQ",            0.0,  0.05, 0.00305, format="%.5f")
        ddp  = c2.number_input("Jitter:DDP",          0.0,  0.15, 0.00992, format="%.5f")
        shim = c3.number_input("MDVP:Shimmer",        0.0,   0.2, 0.02971, format="%.5f")
        sdb  = c1.number_input("MDVP:Shimmer(dB)",    0.0,   3.0, 0.28270, format="%.4f")
        apq3 = c2.number_input("Shimmer:APQ3",        0.0,   0.1, 0.01552, format="%.5f")
        apq5 = c3.number_input("Shimmer:APQ5",        0.0,  0.15, 0.02110, format="%.5f")
        apq  = c1.number_input("MDVP:APQ",            0.0,   0.2, 0.02901, format="%.5f")
        dda  = c2.number_input("Shimmer:DDA",         0.0,   0.3, 0.04655, format="%.5f")
        nhr  = c3.number_input("NHR",                 0.0,   0.5, 0.02485, format="%.5f")
        hnr  = c1.number_input("HNR",                 5.0,  40.0,  21.886, format="%.3f")
        rpde = c2.number_input("RPDE",                0.1,   1.0, 0.49860, format="%.5f")
        dfa  = c3.number_input("DFA",                 0.5,   1.0, 0.71815, format="%.5f")
        sp1  = c1.number_input("spread1",            -8.0,  -1.0,-5.68432, format="%.5f")
        sp2  = c2.number_input("spread2",             0.0,   0.5, 0.22629, format="%.5f")
        d2   = c3.number_input("D2",                  1.0,   4.0, 2.38144, format="%.5f")
        ppe  = c1.number_input("PPE",                 0.0,   0.6, 0.20646, format="%.5f")

        # Build input dict matching exact scaler order
        inputs_p = {
            'MDVP:Fo(Hz)': fo,   'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo,
            'MDVP:Jitter(%)': jit, 'MDVP:Jitter(Abs)': jabs, 'MDVP:RAP': rap,
            'MDVP:PPQ': ppq,     'Jitter:DDP': ddp,   'MDVP:Shimmer': shim,
            'MDVP:Shimmer(dB)': sdb, 'Shimmer:APQ3': apq3, 'Shimmer:APQ5': apq5,
            'MDVP:APQ': apq,     'Shimmer:DDA': dda,  'NHR': nhr,
            'HNR': hnr,          'RPDE': rpde,         'DFA': dfa,
            'spread1': sp1,      'spread2': sp2,       'D2': d2,
            'PPE': ppe
        }

        if st.button("🔍 Run Parkinson's Prediction", use_container_width=True):
            with st.spinner("Analysing voice features…"):
                pred, proba = predict("parkinsons", inputs_p, FEATURES_PARKINSONS)
            if pred is not None:
                show_result(pred, proba, "Parkinson's")
                top_labels = ["PPE", "RPDE", "DFA", "HNR", "spread1"]
                top_vals   = [min(round(abs(inputs_p[k]) /
                               max(abs(inputs_p[k]) + 1e-9, 10), 2), 1.0)
                               for k in top_labels]
                st.pyplot(feature_bar_chart(top_labels, top_vals,
                          "Key Feature Profile"), use_container_width=True)

    # ── KIDNEY DISEASE ────────────────────────────────────────────────────────
    elif disease == "Kidney Disease":
        from sklearn.preprocessing import LabelEncoder
        st.subheader("🫘 Kidney Disease Prediction")
        st.caption("24 clinical features from blood and urine tests.")

        c1, c2, c3 = st.columns(3)
        age  = c1.number_input("Age",                     0,  100,  48)
        bp   = c2.number_input("Blood Pressure",          0,  180,  80)
        sg   = c3.number_input("Specific Gravity",    1.005,1.030,1.020, step=0.001, format="%.3f")
        al   = c1.number_input("Albumin (0-5)",           0,    5,   0)
        su   = c2.number_input("Sugar (0-5)",             0,    5,   0)
        rbc  = c3.selectbox("RBC in Urine",   ["normal","abnormal"])
        pc   = c1.selectbox("Pus Cell",        ["normal","abnormal"])
        pcc  = c2.selectbox("Pus Cell Clumps", ["notpresent","present"])
        ba   = c3.selectbox("Bacteria",        ["notpresent","present"])
        bgr  = c1.number_input("Blood Glucose (mg/dL)",  50,  500, 100)
        bu   = c2.number_input("Blood Urea",              0,  400,  40)
        sc   = c3.number_input("Serum Creatinine",      0.0, 80.0, 1.2, format="%.1f")
        sod  = c1.number_input("Sodium",                 50,  200, 138)
        pot  = c2.number_input("Potassium",             0.0, 50.0, 4.5, format="%.1f")
        hemo = c3.number_input("Hemoglobin",            0.0, 20.0,13.5, format="%.1f")
        pcv  = c1.number_input("Packed Cell Volume",      0,   60,  41)
        wc   = c2.number_input("White Blood Cells",    2000,20000,8000)
        rc_v = c3.number_input("Red Blood Cells",       0.0, 10.0, 4.9, format="%.1f")
        htn  = c1.selectbox("Hypertension",    ["no","yes"])
        dm   = c2.selectbox("Diabetes Mellitus",["no","yes"])
        cad  = c3.selectbox("Coronary Artery Disease",["no","yes"])
        appet= c1.selectbox("Appetite",        ["good","poor"])
        pe   = c2.selectbox("Pedal Edema",     ["no","yes"])
        ane  = c3.selectbox("Anemia",          ["no","yes"])

        # Encode text columns
        le = LabelEncoder()
        def enc(col, val):
            return le.fit_transform([val])[0]

        # Build input dict in EXACT scaler order
        inputs_k = {
            'age':   float(age),
            'bp':    float(bp),
            'sg':    float(sg),
            'al':    float(al),
            'su':    float(su),
            'rbc':   enc('rbc',   rbc),
            'pc':    enc('pc',    pc),
            'pcc':   enc('pcc',   pcc),
            'ba':    enc('ba',    ba),
            'bgr':   float(bgr),
            'bu':    float(bu),
            'sc':    float(sc),
            'sod':   float(sod),
            'pot':   float(pot),
            'hemo':  float(hemo),
            'pcv':   float(pcv),
            'wc':    float(wc),
            'rc':    float(rc_v),
            'htn':   enc('htn',   htn),
            'dm':    enc('dm',    dm),
            'cad':   enc('cad',   cad),
            'appet': enc('appet', appet),
            'pe':    enc('pe',    pe),
            'ane':   enc('ane',   ane),
        }

        if st.button("🔍 Run Kidney Disease Prediction", use_container_width=True):
            with st.spinner("Analysing clinical markers…"):
                pred, proba = predict("kidney", inputs_k, FEATURES_KIDNEY)
            if pred is not None:
                show_result(pred, proba, "Kidney")
                top_labels = ["Hemoglobin", "Blood Pressure",
                              "Serum Creatinine", "Blood Urea", "Sodium"]
                top_vals = [
                    round(min(inputs_k["hemo"] / 20.0,  1.0), 2),
                    round(min(inputs_k["bp"]   / 180.0, 1.0), 2),
                    round(min(inputs_k["sc"]   / 80.0,  1.0), 2),
                    round(min(inputs_k["bu"]   / 400.0, 1.0), 2),
                    round(min(inputs_k["sod"]  / 200.0, 1.0), 2),
                ]
                st.pyplot(feature_bar_chart(top_labels, top_vals,
                          "Key Clinical Markers"), use_container_width=True)

    # ── LIVER DISEASE ─────────────────────────────────────────────────────────
    elif disease == "Liver Disease":
        st.subheader("🫁 Liver Disease Prediction")
        st.caption("10 biochemical features from blood panel.")

        c1, c2 = st.columns(2)
        age_l  = c1.number_input("Age",                        4,   90,  45)
        gender = c2.selectbox("Gender", ["Male", "Female"])
        tb     = c1.number_input("Total Bilirubin",          0.0, 75.0, 0.9, format="%.1f")
        db     = c2.number_input("Direct Bilirubin",         0.0, 20.0, 0.2, format="%.1f")
        alkp   = c1.number_input("Alkaline Phosphotase",      60, 2000, 200)
        alt    = c2.number_input("Alamine Aminotransferase",   1, 2000,  30)
        ast    = c1.number_input("Aspartate Aminotransferase", 1, 5000,  32)
        tp     = c2.number_input("Total Proteins",           0.0, 10.0, 7.0, format="%.1f")
        alb    = c1.number_input("Albumin",                  0.0,  6.0, 3.5, format="%.1f")
        agr    = c2.number_input("Albumin/Globulin Ratio",   0.0,  3.0, 1.0, format="%.2f")

        # Build input dict in EXACT scaler order
        inputs_l = {
            'Age':                        float(age_l),
            'Gender':                     1.0 if gender == "Male" else 0.0,
            'Total_Bilirubin':            float(tb),
            'Direct_Bilirubin':           float(db),
            'Alkaline_Phosphotase':       float(alkp),
            'Alamine_Aminotransferase':   float(alt),
            'Aspartate_Aminotransferase': float(ast),
            'Total_Protiens':             float(tp),
            'Albumin':                    float(alb),
            'Albumin_and_Globulin_Ratio': float(agr),
        }

        if st.button("🔍 Run Liver Disease Prediction", use_container_width=True):
            with st.spinner("Analysing liver panel…"):
                pred, proba = predict("liver", inputs_l, FEATURES_LIVER)
            if pred is not None:
                show_result(pred, proba, "Liver")
                top_labels = ["T.Bilirubin", "D.Bilirubin", "ALP", "ALT", "AST"]
                top_vals = [
                    round(min(inputs_l["Total_Bilirubin"]            / 75.0,   1.0), 2),
                    round(min(inputs_l["Direct_Bilirubin"]           / 20.0,   1.0), 2),
                    round(min(inputs_l["Alkaline_Phosphotase"]       / 2000.0, 1.0), 2),
                    round(min(inputs_l["Alamine_Aminotransferase"]   / 2000.0, 1.0), 2),
                    round(min(inputs_l["Aspartate_Aminotransferase"] / 5000.0, 1.0), 2),
                ]
                st.pyplot(feature_bar_chart(top_labels, top_vals,
                          "Liver Panel Profile"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  PATIENT HISTORY PAGE
# ════════════════════════════════════════════════════════════════════════════
elif page == "Patient History":
    st.subheader("📋 Recent Prediction History")
    st.info("This shows sample data. Real predictions will appear as you use the app.")
    sample_data = {
        "Patient ID": ["#1284","#1283","#1282","#1281","#1280"],
        "Disease":    ["Parkinson's","Kidney","Liver","Parkinson's","Kidney"],
        "Result":     ["Negative","Negative","Positive","Negative","Positive"],
        "Confidence": ["92.1%","98.4%","74.3%","88.6%","95.2%"],
        "Risk Level": ["🟢 Low","🟢 Low","🟠 High","🟢 Low","🔴 Critical"],
    }
    st.dataframe(pd.DataFrame(sample_data),
                 use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
#  MODEL REPORTS PAGE
# ════════════════════════════════════════════════════════════════════════════
elif page == "Model Reports":
    st.subheader("📊 Model Performance Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Parkinson's Accuracy", "94.87%", "Random Forest")
    col2.metric("Kidney Accuracy",      "100%",   "Random Forest")
    col3.metric("Liver Accuracy",       "83.23%", "Random Forest")

    st.divider()
    st.subheader("All Models Compared")
    st.dataframe(pd.DataFrame({
        "Model":               ["Logistic Regression","Random Forest","SVM","XGBoost"],
        "Parkinson's":         ["89.74%","94.87%","89.74%","94.87%"],
        "Kidney":              ["100%","100%","98.75%","98.75%"],
        "Liver (after SMOTE)": ["74.85%","83.23%","73.65%","82.04%"],
    }), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Evaluation Plots")
    st.info("Run your training notebook to generate plots. They appear here automatically.")
    for disease_name, slug in [("Parkinson's","parkinsons"),
                                ("Kidney","kidney"),
                                ("Liver","liver")]:
        path = os.path.join("plots", f"{slug}_report.png")
        if os.path.exists(path):
            st.image(path, caption=f"{disease_name} — Model Report",
                     use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
#  ABOUT PAGE
# ════════════════════════════════════════════════════════════════════════════
elif page == "About":
    st.subheader("ℹ️ About This Project")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Objective")
        st.markdown("""
- Early detection of Parkinson's, Kidney and Liver disease
- Decision support for healthcare providers
- Rapid risk assessment to reduce diagnostic time
- Secure local inference — no data leaves your machine
        """)
        st.subheader("Workflow")
        st.markdown("""
1. **Input** — Enter patient symptoms and test values
2. **Preprocessing** — Encode, scale and validate inputs
3. **Inference** — Trained model predicts probability
4. **Output** — Risk level, confidence, recommendation
        """)

    with col2:
        st.subheader("Tech Stack")
        st.table(pd.DataFrame({
            "Layer":      ["Frontend","ML Models","Data","Charts","Storage"],
            "Technology": ["Streamlit","Scikit-learn & XGBoost",
                           "Pandas & NumPy","Matplotlib","Pickle (.pkl)"],
        }))
        st.subheader("Datasets")
        st.table(pd.DataFrame({
            "Disease":   ["Parkinson's","Kidney","Liver"],
            "Dataset":   ["UCI Parkinson's","UCI CKD","Indian Liver Patient"],
            "Rows":      [195, 400, 583],
        }))

    st.divider()
    st.warning("⚠️ This tool is for educational purposes only. Always consult a qualified healthcare professional.")