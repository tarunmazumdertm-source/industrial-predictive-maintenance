"""Predict inspection priority from simulated industrial motor telemetry."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from common import SEED, choose_threshold, classification_metrics

TITLE = "Predictive maintenance — industrial equipment"

def make_data(n_assets=180, readings=24):
    r = np.random.default_rng(SEED)
    parts = []
    for asset in range(n_assets):
        hours = np.linspace(300, 18000, readings) + r.normal(0, 100, readings)
        load = r.uniform(.25, 1, readings)
        wear = hours / 18000 + r.normal(0,.1,readings)
        vibration = 1.5 + 2.1 * wear + .6*load + r.normal(0,.45,readings)
        temperature = 52 + 20*load + 7*wear + r.normal(0,4,readings)
        pressure = 100 - 8*wear + r.normal(0,3,readings)
        risk = -6.3 + .94*vibration + .035*temperature + 1.2*wear - .014*pressure
        failure = r.binomial(1,1/(1+np.exp(-risk)))
        parts.append(pd.DataFrame({"asset":asset,"hours":hours,"load":load,"vibration":vibration,
                                   "temperature":temperature,"pressure":pressure,"failure":failure}))
    return pd.concat(parts,ignore_index=True)

def run(use_llm=False):
    df = make_data()
    features = ["hours","load","vibration","temperature","pressure"]
    trainval, test = next(GroupShuffleSplit(n_splits=1,test_size=.22,random_state=SEED).split(df,groups=df.asset))
    tr_rel, va_rel = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(df.iloc[trainval],groups=df.asset.iloc[trainval]))
    train, val = trainval[tr_rel], trainval[va_rel]
    model = RandomForestClassifier(n_estimators=140,max_depth=6,min_samples_leaf=15,
                                   class_weight="balanced",random_state=SEED,n_jobs=2)
    model.fit(df.iloc[train][features],df.failure.iloc[train])
    threshold = choose_threshold(df.failure.iloc[val],model.predict_proba(df.iloc[val][features])[:,1],.75)
    p = model.predict_proba(df.iloc[test][features])[:,1]
    result = df.iloc[test][["asset"]+features].copy()
    result["risk_score"] = p
    result["inspection_priority"] = np.where(p>=threshold,"review","routine")
    return {"project":TITLE,"data":"Synthetic telemetry; no real machine data.","evaluation":classification_metrics(df.failure.iloc[test],p,threshold),
            "split":"Separate assets in train, validation and test sets","feature_importance":dict(zip(features,model.feature_importances_.round(3))),
            "example_reviews":result.nlargest(5,"risk_score").round(3).to_dict("records"),
            "decision":"Prioritize technician review only; never stop machines automatically."}
