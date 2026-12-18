"""Held-out equipment ablation: compare elapsed time and sensor contributions."""
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from main import fleet

SEEDS=(5,17,42)
def evaluate(seed):
    x,y,g=fleet(devices=40,seed=seed)
    # Assign entire devices, never random rows. Fit every model on train only.
    rng=np.random.default_rng(seed+1000)
    train_ids=rng.permutation(np.unique(g))[:30]
    train=np.isin(g,train_ids);test=~train
    assert not set(g[train])&set(g[test])
    # Empirical median lifetime among training devices: a realistic age-only baseline.
    lifetimes=[float((x[g==d,0]+y[g==d])[0]) for d in train_ids]
    pred={"constant":np.full(test.sum(),np.median(y[train])),
          "age_baseline":np.maximum(0,np.median(lifetimes)-x[test,0])}
    for name,cols in (("age_only_rf",[0]),("sensors_only_rf",[1,2,3]),("all_features_rf",[0,1,2,3])):
        m=RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=1).fit(x[train][:,cols],y[train])
        pred[name]=m.predict(x[test][:,cols])
    groups=g[test];target=y[test]
    metrics={}
    for name,p in pred.items():
        per_device=[float(mean_absolute_error(target[groups==d],p[groups==d])) for d in sorted(set(groups))]
        metrics[name]={"row_mae":float(mean_absolute_error(target,p)),
                       "mean_device_mae":float(np.mean(per_device)),
                       "worst_device_mae":max(per_device),
                       "per_device_mae":per_device}
    return {"seed":seed,"train_devices":sorted(train_ids.tolist()),"test_devices":sorted(set(groups.tolist())),"metrics":metrics}

def run():
    results=[evaluate(seed) for seed in SEEDS]
    return {"scope":"synthetic simulator; independent devices within each fleet; not field validation",
            "seeds":list(SEEDS),"runs":results,
            "mean_device_mae_across_fleets":{k:float(np.mean([r["metrics"][k]["mean_device_mae"] for r in results])) for k in results[0]["metrics"]}}

if __name__=="__main__":print(json.dumps(run(),indent=2,allow_nan=False))
