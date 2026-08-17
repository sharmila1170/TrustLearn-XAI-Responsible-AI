import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

SEED = 42
np.random.seed(SEED)
DATA_DIR, MODEL_DIR = 'data', 'model'
os.makedirs(DATA_DIR, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)

def generate_dataset(n=1200):
    rng = np.random.default_rng(SEED)
    gender = rng.choice(['Female','Male'], n, p=[.5,.5])
    attendance = np.clip(rng.normal(78,12,n),40,100)
    study_hours = np.clip(rng.normal(3.5,1.6,n),.5,9)
    previous_score = np.clip(rng.normal(68,14,n),25,100)
    assignment_score = np.clip(rng.normal(70,15,n),20,100)
    participation = np.clip(rng.normal(65,18,n),0,100)
    sleep_hours = np.clip(rng.normal(7,1.2,n),4,10)
    family_support = rng.choice(['Low','Medium','High'], n, p=[.2,.5,.3])
    internet_access = rng.choice(['No','Yes'], n, p=[.12,.88])
    support = pd.Series(family_support).map({'Low':-5,'Medium':0,'High':5}).to_numpy()
    internet = np.where(internet_access=='Yes',3,-3)
    latent = (.30*attendance + 2.8*study_hours + .30*previous_score + .20*assignment_score + .08*participation + 1.8*sleep_hours + support + internet + rng.normal(0,8,n))
    at_risk = (latent < np.median(latent)).astype(int)
    return pd.DataFrame({
        'attendance':np.round(attendance,2),'study_hours':np.round(study_hours,2),
        'previous_score':np.round(previous_score,2),'assignment_score':np.round(assignment_score,2),
        'participation':np.round(participation,2),'sleep_hours':np.round(sleep_hours,2),
        'family_support':family_support,'internet_access':internet_access,'gender':gender,'at_risk':at_risk})

def main():
    df=generate_dataset(); df.to_csv(f'{DATA_DIR}/student_performance.csv',index=False)
    features=['attendance','study_hours','previous_score','assignment_score','participation','sleep_hours','family_support','internet_access']
    X=pd.get_dummies(df[features],drop_first=False); y=df.at_risk
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    model=RandomForestClassifier(n_estimators=250,max_depth=7,min_samples_leaf=4,random_state=SEED,class_weight='balanced')
    model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    print('=== TrustLearn-XAI Model Evaluation ===')
    for k,v in {'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0),'roc_auc':roc_auc_score(yte,prob)}.items(): print(f'{k.upper():10s}: {v:.4f}')
    print('\nConfusion Matrix:\n',confusion_matrix(yte,pred))
    joblib.dump(model,f'{MODEL_DIR}/model.joblib'); joblib.dump(list(X.columns),f'{MODEL_DIR}/feature_columns.joblib'); joblib.dump(features,f'{MODEL_DIR}/raw_features.joblib')
    audit=df.loc[Xte.index].copy(); audit['prediction']=pred; audit['risk_probability']=prob; audit.to_csv(f'{DATA_DIR}/audit_predictions.csv',index=False)
    print('\nProject files generated successfully.')
if __name__=='__main__': main()
