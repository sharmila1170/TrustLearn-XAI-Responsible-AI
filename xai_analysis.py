import os, joblib, pandas as pd, matplotlib.pyplot as plt, shap
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from lime.lime_tabular import LimeTabularExplainer
os.makedirs('outputs',exist_ok=True)
model=joblib.load('model/model.joblib'); cols=joblib.load('model/feature_columns.joblib'); df=pd.read_csv('data/student_performance.csv')
raw=['attendance','study_hours','previous_score','assignment_score','participation','sleep_hours','family_support','internet_access']
X=pd.get_dummies(df[raw],drop_first=False).reindex(columns=cols,fill_value=0)
imp=pd.Series(model.feature_importances_,index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(9,5)); imp.head(12).sort_values().plot(kind='barh'); plt.title('Random Forest Feature Importance'); plt.tight_layout(); plt.savefig('outputs/feature_importance.png',dpi=160); plt.close()
perm=permutation_importance(model,X,df.at_risk,n_repeats=8,random_state=42); pi=pd.Series(perm.importances_mean,index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(9,5)); pi.head(12).sort_values().plot(kind='barh'); plt.title('Permutation Feature Importance'); plt.tight_layout(); plt.savefig('outputs/permutation_importance.png',dpi=160); plt.close()
explainer=shap.TreeExplainer(model); sample=X.sample(min(300,len(X)),random_state=42); sv=explainer.shap_values(sample); sv=sv[1] if isinstance(sv,list) else sv; sv=sv[:,:,1] if getattr(sv,'ndim',2)==3 else sv
plt.figure(); shap.summary_plot(sv,sample,show=False); plt.tight_layout(); plt.savefig('outputs/shap_summary.png',dpi=160,bbox_inches='tight'); plt.close()
try:
 PartialDependenceDisplay.from_estimator(model,X,['attendance'],kind='average'); plt.title('PDP - Attendance'); plt.tight_layout(); plt.savefig('outputs/pdp_attendance.png',dpi=160); plt.close()
 PartialDependenceDisplay.from_estimator(model,X,['attendance'],kind='individual'); plt.title('ICE - Attendance'); plt.tight_layout(); plt.savefig('outputs/ice_attendance.png',dpi=160); plt.close()
except Exception as e: print('PDP/ICE skipped:',e)
lime=LimeTabularExplainer(X.to_numpy(),feature_names=list(X.columns),class_names=['Low Risk','At Risk'],mode='classification',random_state=42); exp=lime.explain_instance(X.iloc[0].to_numpy(),model.predict_proba,num_features=min(8,X.shape[1])); exp.save_to_file('outputs/lime_explanation.html')
print('XAI analysis complete. See outputs/.')
