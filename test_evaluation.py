import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from src.evaluate_model import make_model,evaluate_predictions

def test_pipeline_contains_scaler():
    assert "scaler" in make_model().named_steps

def test_metric_outputs_and_bounds():
    y=np.array([1,1,0,0,1,0]); p=np.array([1,0,0,0,1,1]); s=np.array([.9,.4,.2,.1,.8,.7])
    result=evaluate_predictions(y,p,s)
    assert set(result)=={"accuracy","precision","recall","f1","roc_auc","average_precision"}
    assert all(0<=v<=1 for v in result.values())

def test_stratified_folds_keep_class_ratio():
    ds=load_breast_cancer(); y=(ds.target==0).astype(int)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    ratios=[y[test].mean() for _,test in cv.split(ds.data,y)]
    assert max(ratios)-min(ratios)<.02

def test_binary_positive_class_encoding():
    ds=load_breast_cancer(); y=(ds.target==0).astype(int)
    assert set(np.unique(y))=={0,1}
