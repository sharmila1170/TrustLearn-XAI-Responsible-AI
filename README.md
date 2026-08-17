# TrustLearn-XAI

**Explainable & Responsible AI Based Student Performance Prediction**

This project is designed around the attached course material. The course identifies fairness, accountability, transparency and privacy as Responsible AI principles, and recommends SHAP, PDP and ICE for Student Performance Prediction. It also covers LIME and feature importance.

## What the project does
- Predicts whether a student is potentially at academic risk.
- Uses Random Forest on tabular student-performance features.
- Explains predictions with SHAP and LIME.
- Shows feature importance, PDP and ICE.
- Audits group-level fairness using gender, which is excluded from training.
- Uses synthetic data so no real student personal data is required.

## Run
```bash
pip install -r requirements.txt
python train_model.py
python xai_analysis.py
python fairness_audit.py
streamlit run app.py
```

## Important
This is an academic prototype and must not be used as the sole basis for real student admissions, disciplinary, scholarship or other high-impact decisions.
