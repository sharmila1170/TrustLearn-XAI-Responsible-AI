# TrustLearn-XAI — Mini Project Report

## 1. Title
TrustLearn-XAI: Explainable and Responsible AI Based Student Performance Prediction

## 2. Problem Statement
Student performance prediction can help identify learners who may need academic support. A responsible system should explain its predictions and consider fairness, privacy, transparency and accountability.

## 3. Objectives
1. Predict potential academic risk.
2. Explain individual predictions using SHAP and LIME.
3. Analyze global behavior using feature importance, PDP and ICE.
4. Audit possible group-level differences.
5. Demonstrate privacy-conscious, human-in-the-loop Responsible AI.

## 4. Technologies
Python, Pandas, NumPy, Scikit-learn, SHAP, LIME, Matplotlib and Streamlit.

## 5. Model
Random Forest classifier.

## 6. Features
Attendance, study hours, previous score, assignment score, participation, sleep hours, family support and internet access. Gender is excluded from model training and retained only for fairness auditing.

## 7. Explainability
SHAP gives feature contributions, LIME gives a local interpretable explanation, feature importance gives a global ranking, PDP shows average feature effects, and ICE shows individual conditional behavior.

## 8. Responsible AI
**Fairness:** compare predicted-positive rate, TPR and FPR across groups.\n**Transparency:** disclose model type, inputs, explanations and limitations.\n**Privacy:** synthetic data and no direct identifiers.\n**Accountability:** human review, monitoring and documentation.

## 9. Expected Output
A Streamlit dashboard with prediction, local SHAP/LIME explanations, global XAI plots, PDP/ICE and fairness audit.

## 10. Conclusion
The project demonstrates how Explainable AI can be combined with Responsible AI principles to create a more transparent and trustworthy educational ML prototype.
