import pandas as pd
from sklearn.metrics import confusion_matrix

df=pd.read_csv('data/audit_predictions.csv')
def rates(g):
 y=g.at_risk.to_numpy(); p=g.prediction.to_numpy(); tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
 return {'samples':len(g),'predicted_at_risk_rate':p.mean(),'true_positive_rate':tp/(tp+fn) if tp+fn else 0,'false_positive_rate':fp/(fp+tn) if fp+tn else 0}
r={k:rates(g) for k,g in df.groupby('gender')}
print('=== Responsible AI Fairness Audit ===')
for k,v in r.items(): print(k,v)
g=list(r); 
if len(g)>=2:
 print('Demographic parity rate gap:',abs(r[g[0]]['predicted_at_risk_rate']-r[g[1]]['predicted_at_risk_rate']))
 print('Equal opportunity (TPR) gap:',abs(r[g[0]]['true_positive_rate']-r[g[1]]['true_positive_rate']))
print('Gender is excluded from model training and used only for auditing.')
