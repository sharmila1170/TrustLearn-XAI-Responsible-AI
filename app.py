import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import PartialDependenceDisplay

st.set_page_config(
    page_title="TrustLearn-XAI",
    page_icon="🔎",
    layout="wide"
)

# -----------------------------
# Load model/data only once
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("model/model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("data/student_performance.csv")

if not os.path.exists("model/model.joblib"):
    st.error("Model not found. Run: python train_model.py")
    st.stop()

model = load_model()
df = load_data()
cols = joblib.load("model/feature_columns.joblib")

raw = [
    "attendance",
    "study_hours",
    "previous_score",
    "assignment_score",
    "participation",
    "sleep_hours",
    "family_support",
    "internet_access"
]

# -----------------------------
# Header
# -----------------------------
st.title("🔎 TrustLearn-XAI")
st.subheader("Explainable & Responsible AI for Student Performance Prediction")
st.info(
    "Educational prototype only. Do not use the prediction as the sole "
    "basis for real student decisions."
)

# IMPORTANT:
# Use radio navigation instead of st.tabs().
# st.tabs() renders ALL tab contents, so SHAP/PDP/ICE/LIME were being
# recalculated whenever a slider changed, which could make the browser
# appear frozen.

page = st.radio(
    "Navigate",
    ["Prediction", "Why this prediction?", "Global XAI", "Responsible AI"],
    horizontal=True
)

# ============================================================
# 1. PREDICTION
# ============================================================
if page == "Prediction":
    st.header("Student Risk Prediction")

    c1, c2 = st.columns(2)

    with c1:
        attendance = st.slider(
            "Attendance (%)", 40.0, 100.0, 80.0, step=1.0
        )
        study_hours = st.slider(
            "Study hours/day", 0.5, 9.0, 3.5, step=0.5
        )
        previous_score = st.slider(
            "Previous score", 25.0, 100.0, 70.0, step=1.0
        )
        assignment_score = st.slider(
            "Assignment score", 20.0, 100.0, 70.0, step=1.0
        )

    with c2:
        participation = st.slider(
            "Participation (%)", 0.0, 100.0, 65.0, step=1.0
        )
        sleep_hours = st.slider(
            "Sleep hours/day", 4.0, 10.0, 7.0, step=0.5
        )
        family_support = st.selectbox(
            "Family support", ["Low", "Medium", "High"]
        )
        internet_access = st.selectbox(
            "Internet access", ["No", "Yes"]
        )

    row = pd.DataFrame([{
        "attendance": attendance,
        "study_hours": study_hours,
        "previous_score": previous_score,
        "assignment_score": assignment_score,
        "participation": participation,
        "sleep_hours": sleep_hours,
        "family_support": family_support,
        "internet_access": internet_access
    }])

    Xin = (
        pd.get_dummies(row, drop_first=False)
        .reindex(columns=cols, fill_value=0)
    )

    if st.button("Predict Risk", type="primary"):
        p = float(model.predict_proba(Xin)[0, 1])
        pred = int(p >= 0.5)

        if pred:
            st.warning(f"Prediction: AT RISK (probability {p:.1%})")
        else:
            st.success(f"Prediction: LOW RISK (probability {(1-p):.1%})")

        st.caption(
            "Probability is a model estimate, not a diagnosis or guarantee."
        )

# ============================================================
# 2. LOCAL XAI
# ============================================================
elif page == "Why this prediction?":
    st.header("🔍 Why This Prediction?")

    idx = st.number_input(
        "Example student row",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    row = df.iloc[[int(idx)]][raw]
    Xr = (
        pd.get_dummies(row, drop_first=False)
        .reindex(columns=cols, fill_value=0)
    )

    probability = float(model.predict_proba(Xr)[0, 1])
    st.write(f"At-risk probability: **{probability:.2%}**")

    st.subheader("SHAP Explanation")

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xr)

        if isinstance(sv, list):
            local = sv[1][0]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                local = arr[0, :, 1]
            else:
                local = arr[0]

        e = pd.DataFrame({
            "feature": cols,
            "SHAP contribution": local
        })
        e["abs"] = e["SHAP contribution"].abs()
        e = e.sort_values("abs", ascending=False).head(8)

        st.dataframe(
            e[["feature", "SHAP contribution"]],
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        e.sort_values("SHAP contribution").plot(
            x="feature",
            y="SHAP contribution",
            kind="barh",
            ax=ax,
            legend=False
        )
        ax.axvline(0, linewidth=1)
        ax.set_title("Local SHAP Explanation")
        st.pyplot(fig)
        plt.close(fig)

    except Exception as exc:
        st.error(f"SHAP error: {exc}")

    st.subheader("LIME Explanation")

    try:
        bg = (
            pd.get_dummies(df[raw], drop_first=False)
            .reindex(columns=cols, fill_value=0)
        )

        explainer_lime = LimeTabularExplainer(
            bg.to_numpy(),
            feature_names=list(cols),
            class_names=["Low Risk", "At Risk"],
            mode="classification",
            random_state=42
        )

        exp = explainer_lime.explain_instance(
            Xr.iloc[0].to_numpy(),
            model.predict_proba,
            num_features=min(8, len(cols))
        )

        st.components.v1.html(
            exp.as_html(),
            height=500,
            scrolling=True
        )

    except Exception as exc:
        st.warning(f"LIME error: {exc}")

# ============================================================
# 3. GLOBAL XAI
# ============================================================
elif page == "Global XAI":
    st.header("📊 Global Explainability")

    imp = pd.Series(
        model.feature_importances_,
        index=cols
    ).sort_values(ascending=False)

    st.subheader("Feature Importance")

    fig, ax = plt.subplots(figsize=(9, 5))
    imp.head(12).sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Random Forest Feature Importance")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("SHAP Summary")

    try:
        Xa = (
            pd.get_dummies(df[raw], drop_first=False)
            .reindex(columns=cols, fill_value=0)
        )

        sample = Xa.sample(
            min(150, len(Xa)),
            random_state=42
        )

        sv = shap.TreeExplainer(model).shap_values(sample)

        if isinstance(sv, list):
            sv = sv[1]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                sv = arr[:, :, 1]

        fig = plt.figure(figsize=(9, 5))
        shap.summary_plot(
            sv,
            sample,
            show=False
        )
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    except Exception as exc:
        st.warning(f"SHAP summary error: {exc}")

    st.subheader("PDP / ICE")

    try:
        Xa = (
            pd.get_dummies(df[raw], drop_first=False)
            .reindex(columns=cols, fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        PartialDependenceDisplay.from_estimator(
            model,
            Xa,
            ["attendance"],
            kind="average",
            ax=ax
        )
        ax.set_title("PDP - Attendance")
        st.pyplot(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        PartialDependenceDisplay.from_estimator(
            model,
            Xa,
            ["attendance"],
            kind="individual",
            ax=ax
        )
        ax.set_title("ICE - Attendance")
        st.pyplot(fig)
        plt.close(fig)

    except Exception as exc:
        st.warning(f"PDP/ICE error: {exc}")

# ============================================================
# 4. RESPONSIBLE AI
# ============================================================
else:
    st.header("🛡️ Responsible AI Dashboard")

    st.markdown("""
### Fairness
- `gender` is not used as a model feature.
- It is retained separately for fairness auditing.
- Audit metrics include predicted at-risk rate, TPR and FPR.

### Transparency
- Model: Random Forest.
- Global: feature importance, SHAP, PDP and ICE.
- Local: SHAP and LIME.

### Privacy
- The demo uses synthetic data.
- No names, IDs, addresses or contact details are collected.

### Accountability
- Human review is required for real decisions.
- Model performance and fairness should be monitored.
- Model/data/threshold changes should be documented.

### Limitation
Fairness metrics alone do not prove that a system is ethical; the
target, labels, features, thresholds and intervention policy must also
be reviewed.
""")

    if os.path.exists("data/audit_predictions.csv"):
        a = pd.read_csv("data/audit_predictions.csv")
        rows = []

        for g, x in a.groupby("gender"):
            y = x.at_risk.to_numpy()
            p = x.prediction.to_numpy()

            from sklearn.metrics import confusion_matrix
            tn, fp, fn, tp = confusion_matrix(
                y, p, labels=[0, 1]
            ).ravel()

            rows.append({
                "Group": g,
                "Samples": len(x),
                "Predicted At-Risk Rate": round(float(p.mean()), 4),
                "TPR/Recall": round(
                    float(tp / (tp + fn)) if tp + fn else 0,
                    4
                ),
                "FPR": round(
                    float(fp / (fp + tn)) if fp + tn else 0,
                    4
                )
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True
        )