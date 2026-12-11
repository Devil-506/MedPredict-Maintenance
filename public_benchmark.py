import argparse,io,json,zipfile,urllib.request,tempfile
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
URL="https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip"
SENSORS=["TS1","TS2","TS3","TS4","VS1","FS1","FS2"]
def feature_matrix(a):
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError("Invalid sensor matrix")
    return np.column_stack([a.mean(1),a.std(1),a.min(1),a.max(1),np.quantile(a,.25,axis=1),np.quantile(a,.75,axis=1)])
def load(path):
    with zipfile.ZipFile(path) as z:
        def read(name):
            candidates=[n for n in z.namelist() if n.split("/")[-1]==name]
            if len(candidates)!=1:raise ValueError("Missing or ambiguous "+name)
            with z.open(candidates[0]) as f:return np.loadtxt(f,ndmin=2)
        profile=read("profile.txt")
        x=np.column_stack([feature_matrix(read(s+".txt")) for s in SENSORS])
    if len(x)!=len(profile) or profile.shape[1]!=5:raise ValueError("Profile mismatch")
    return x,profile[:,2].astype(int)
def evaluate(x,y):
    # Chronological blocks, not shuffled individual cycles. Adjacent cycles can be correlated.
    cut=int(.70*len(y));gap=20
    if cut<=0 or cut+gap>=len(y):raise ValueError("Insufficient cycles")
    train=np.arange(cut);test=np.arange(cut+gap,len(y))
    m=RandomForestClassifier(n_estimators=150,class_weight="balanced",random_state=42,n_jobs=1).fit(x[train],y[train])
    pred=m.predict(x[test]);classes=[0,1,2];present=sorted(set(y[test].tolist()))
    return {"dataset":"UCI hydraulic test rig 447","target":"pump leakage condition (0=no, 1=weak, 2=severe)","train_cycles":len(train),"gap_cycles":gap,"test_cycles":len(test),"test_classes_present":present,"train_classes_present":sorted(set(y[train].tolist())),"balanced_accuracy":float(balanced_accuracy_score(y[test],pred)),"confusion_matrix":confusion_matrix(y[test],pred,labels=classes).tolist(),"feature_importance":dict(zip([s+"_"+k for s in SENSORS for k in ["mean","std","min","max","q25","q75"]],map(float,m.feature_importances_))),"limitation":"Chronological held-out cycles from one experimental rig; not independent equipment or hospital data. Pump condition classification, not RUL."}
def run(path=None):
    if path:return evaluate(*load(path))
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/"dataset.zip"
        with urllib.request.urlopen(URL,timeout=90) as response,f.open("wb") as out:
            total=0
            while chunk:=response.read(1024*1024):
                total+=len(chunk)
                if total>120*1024*1024:raise ValueError("Download exceeds limit")
                out.write(chunk)
        return evaluate(*load(f))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive");a=p.parse_args()
    print(json.dumps(run(a.archive),indent=2,allow_nan=False))
