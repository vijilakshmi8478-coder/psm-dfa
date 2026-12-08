import pickle,sys,time,zlib,csv,numpy as np,multiprocessing as mp
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import targets as G,learned as L,fastlearn as F
from scale_probe import bacc
X,Y,Gp=pickle.load(open("train_data.pkl","rb")); X=np.array(X);Y=np.array(Y);Gp=np.array(Gp)
if __name__=="__main__":
    aucs=[]
    for tr,te in GroupKFold(5).split(X,Y,Gp):
        m=HGB(max_iter=150,learning_rate=0.1,max_depth=5,random_state=0).fit(X[tr],Y[tr]); aucs.append(roc_auc_score(Y[te],m.predict_proba(X[te])[:,1]))
    print("group-CV AUC",np.round(aucs,3),flush=True)
    # baselines for AUC: EDSM evidence score alone, PSM alone
    print("AUC evidence",round(roc_auc_score(Y,X[:,0]),3),"AUC PSM",round(roc_auc_score(Y,X[:,3]),3),flush=True)
    model=HGB(max_iter=150,learning_rate=0.1,max_depth=5,random_state=0).fit(X,Y); pickle.dump(model,open("model.pkl","wb"))
