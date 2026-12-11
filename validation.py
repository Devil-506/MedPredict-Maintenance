import numpy as np
from sklearn.ensemble import RandomForestRegressor,IsolationForest
from sklearn.metrics import mean_absolute_error,mean_squared_error
from main import fleet

def evaluate():
    runs=[]
    for seed in (5,17,31):
        x,y,g=fleet(48,seed)
        ids=np.random.default_rng(seed+100).permutation(48)
        train_ids=ids[:36];test_ids=ids[36:]
        train=np.isin(g,train_ids);test=np.isin(g,test_ids)
        model=RandomForestRegressor(n_estimators=60,random_state=42,n_jobs=1).fit(x[train],y[train])
        pred=model.predict(x[test]);base=np.full(test.sum(),y[train].mean())
        iso=IsolationForest(random_state=42,contamination=.05).fit(x[train & (x[:,0]<20)][:,1:])
        flags=iso.predict(x[test][:,1:])==-1
        per_device=[]
        for device in sorted(test_ids):
            mask=g[test]==device
            per_device.append({'device':int(device),'n':int(mask.sum()),'mae_steps':float(mean_absolute_error(y[test][mask],pred[mask])),'anomaly_fraction':float(flags[mask].mean())})
        runs.append({'seed':seed,'train_devices':sorted(map(int,train_ids)),'test_devices':sorted(map(int,test_ids)),'mae_steps':float(mean_absolute_error(y[test],pred)),'rmse_steps':float(np.sqrt(mean_squared_error(y[test],pred))),'baseline_mae_steps':float(mean_absolute_error(y[test],base)),'feature_importance':dict(zip(['time_step','vibration','temperature','current'],map(float,model.feature_importances_))),'per_device':per_device})
    return {'runs':runs,'warning':'Synthetic degradation experiment. Anomaly fraction is not detection accuracy; no ground-truth real equipment failures.'}

if __name__=='__main__':
    import json
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
