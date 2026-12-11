import numpy as np,json
from sklearn.ensemble import RandomForestRegressor,IsolationForest
from sklearn.metrics import mean_absolute_error

def fleet(devices=40,seed=5):
    r=np.random.default_rng(seed);rows=[];targets=[];groups=[]
    for device in range(devices):
        life=int(r.integers(70,130));base=r.uniform(.08,.18)
        for t in range(0,life,3):
            wear=t/life;rows.append([t,base+.9*wear**2+r.normal(0,.02),35+14*wear+r.normal(0,.6),1+2*wear+r.normal(0,.1)]);targets.append(life-t);groups.append(device)
    return np.array(rows),np.array(targets),np.array(groups)
def experiment():
    x,y,g=fleet();train=g<30;test=~train;m=RandomForestRegressor(n_estimators=60,random_state=42).fit(x[train],y[train]);pred=m.predict(x[test]);baseline=np.full(test.sum(),y[train].mean());healthy=x[train & (x[:,0]<20)][:,1:];iso=IsolationForest(contamination=.05,random_state=42).fit(healthy);flags=iso.predict(x[test][:,1:])==-1
    return {'held_out_devices':int(len(set(g[test]))),'rul_mae_steps':float(mean_absolute_error(y[test],pred)),'constant_baseline_mae_steps':float(mean_absolute_error(y[test],baseline)),'anomaly_fraction':float(flags.mean())}
if __name__=='__main__': print(json.dumps(experiment(),indent=2))
