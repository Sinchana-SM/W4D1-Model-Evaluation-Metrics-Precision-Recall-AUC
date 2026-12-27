import os, warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold,
    cross_validate, learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
DATA, OUT, MODELS=[ROOT/x for x in ("data","outputs","models")]
SEED=42

def make_model():
    # Keep scaling inside the pipeline: each CV fold fits its own scaler.
    return Pipeline([("scaler",StandardScaler()),
        ("classifier",LogisticRegression(max_iter=3000,class_weight="balanced",random_state=SEED))])

def evaluate_predictions(y_true,y_pred,y_score):
    return {
        "accuracy":accuracy_score(y_true,y_pred),
        "precision":precision_score(y_true,y_pred,zero_division=0),
        "recall":recall_score(y_true,y_pred,zero_division=0),
        "f1":f1_score(y_true,y_pred,zero_division=0),
        "roc_auc":roc_auc_score(y_true,y_score),
        "average_precision":average_precision_score(y_true,y_score)
    }

def run_experiment():
    for folder in (DATA,OUT,MODELS): folder.mkdir(exist_ok=True)
    ds=load_breast_cancer(as_frame=True)
    x=ds.data
    # Original target: malignant=0, benign=1. Recode malignant as positive=1.
    y=(ds.target==0).astype(int)
    frame=x.copy(); frame["malignant"]=y
    frame.to_csv(DATA/"breast_cancer.csv",index=False)
    xtr,xte,ytr,yte=train_test_split(x,y,test_size=.2,stratify=y,random_state=SEED)
    scoring={"precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc"}
    cvrows=[]
    for label,cv in [
        ("KFold",KFold(n_splits=5,shuffle=True,random_state=SEED)),
        ("StratifiedKFold",StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED))]:
        scores=cross_validate(make_model(),xtr,ytr,cv=cv,scoring=scoring,n_jobs=-1)
        for metric in scoring:
            vals=scores["test_"+metric]
            cvrows.append({"cv_strategy":label,"metric":metric,"mean":vals.mean(),"std":vals.std()})
    pd.DataFrame(cvrows).to_csv(OUT/"cross_validation_scores.csv",index=False)

    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    model=make_model()
    cv_result=cross_validate(model,xtr,ytr,cv=cv,scoring=scoring,n_jobs=-1)
    model.fit(xtr,ytr)
    pred=model.predict(xte); prob=model.predict_proba(xte)[:,1]
    metrics=evaluate_predictions(yte,pred,prob)
    pd.DataFrame([metrics]).to_csv(OUT/"evaluation_metrics.csv",index=False)
    joblib.dump(model,MODELS/"evaluated_model.joblib")

    if os.getenv("ENABLE_MLFLOW","0").lower() in {"1","true","yes"}:
        try:
            import mlflow
            mlflow.set_experiment("W4D1-Model-Evaluation")
            with mlflow.start_run(run_name="LogisticRegression-StratifiedCV"):
                mlflow.log_param("cv","StratifiedKFold-5")
                mlflow.log_metrics({"test_"+k:float(v) for k,v in metrics.items()})
                mlflow.log_metrics({"cv_"+k:float(np.mean(cv_result["test_"+k])) for k in scoring})
        except ImportError: warnings.warn("MLflow unavailable; skipped tracking.")

    fpr,tpr,_=roc_curve(yte,prob)
    plt.figure(figsize=(6,5)); plt.plot(fpr,tpr,label=f"ROC-AUC={metrics['roc_auc']:.3f}")
    plt.plot([0,1],[0,1],"--",label="Random baseline"); plt.xlabel("False Positive Rate")
    plt.ylabel("Recall"); plt.title("ROC Curve — Test Set"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"roc_curve.png",dpi=150); plt.close()

    precision,recall,_=precision_recall_curve(yte,prob)
    plt.figure(figsize=(6,5)); plt.plot(recall,precision,label=f"AP={metrics['average_precision']:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve — Test Set")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT/"precision_recall_curve.png",dpi=150); plt.close()

    sizes,tr,va=learning_curve(make_model(),xtr,ytr,cv=cv,scoring="f1",
        train_sizes=np.linspace(.2,1,5),n_jobs=-1,shuffle=True,random_state=SEED)
    tm,vm=tr.mean(axis=1),va.mean(axis=1)
    plt.figure(figsize=(7,5)); plt.plot(sizes,tm,"o-",label="Training F1")
    plt.plot(sizes,vm,"o-",label="Validation F1"); plt.xlabel("Training examples")
    plt.ylabel("F1"); plt.ylim(0,1.05); plt.title("Learning Curve")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT/"learning_curve.png",dpi=150); plt.close()
    gap=tm[-1]-vm[-1]
    diagnosis=("Possible underfitting" if tm[-1]<.75 and vm[-1]<.75 else
        "Possible overfitting" if gap>.10 else "No strong overfit/underfit signal")
    print("Test metrics:",{k:round(float(v),4) for k,v in metrics.items()})
    print(f"Learning-curve diagnosis: {diagnosis} (train-validation gap={gap:.4f})")
    return metrics

if __name__=="__main__": run_experiment()
