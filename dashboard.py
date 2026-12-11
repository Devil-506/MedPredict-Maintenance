import streamlit as st
from portfolio_ui import intro,evidence_panel
from validation import evaluate as extended_evaluate
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor,IsolationForest
from sklearn.metrics import mean_absolute_error
from main import fleet
st.set_page_config(page_title="MedPredict Maintenance",page_icon="🛠️",layout="wide")
st.title("MedPredict Maintenance")
st.caption("INDUSTRY 4.0 / EQUIPMENT RELIABILITY")
st.warning("Artificial degradation curves, not validated maintenance forecasts. RUL is in simulation steps.")
intro("Equipment reliability analytics","Generate equipment fleet → train and test → inspect held-out predictions")
seed=st.sidebar.number_input("Fleet seed",0,10000,5)
devices=st.sidebar.slider("Fleet size",20,80,40)
trees=st.sidebar.slider("Random forest trees",20,160,60,20)
if st.button("Train and evaluate fleet",type="primary"):
    x,y,g=fleet(devices,int(seed))
    train=g<int(.75*devices)
    test=~train
    model=RandomForestRegressor(n_estimators=trees,random_state=42,n_jobs=1).fit(x[train],y[train])
    pred=model.predict(x[test])
    baseline=np.full(test.sum(),y[train].mean())
    iso=IsolationForest(contamination=.05,random_state=42).fit(x[train & (x[:,0]<20)][:,1:])
    flags=iso.predict(x[test][:,1:])==-1
    df=pd.DataFrame(x[test],columns=["time_step","vibration","temperature","current"])
    df["device"]=g[test];df["actual_RUL"]=y[test];df["predicted_RUL"]=pred;df["anomaly"]=flags
    st.session_state["evaluation"]=(df,float(mean_absolute_error(y[test],pred)),float(mean_absolute_error(y[test],baseline)))
if "evaluation" in st.session_state:
    st.header("Results")
    df,mae,base=st.session_state["evaluation"]
    a,b,c=st.columns(3)
    a.metric("Model MAE (steps)",f"{mae:.2f}")
    b.metric("Baseline MAE (steps)",f"{base:.2f}")
    c.metric("Held-out devices",df.device.nunique())
    device=st.selectbox("Inspect held-out device",sorted(int(i) for i in df.device.unique()))
    view=df[df.device==device]
    st.line_chart(view.set_index("time_step")[["actual_RUL","predicted_RUL"]])
    st.subheader("Prediction diagnostics")
    diagnostics=view[["time_step","actual_RUL","predicted_RUL"]].copy()
    diagnostics["residual_steps"]=diagnostics.predicted_RUL-diagnostics.actual_RUL
    st.scatter_chart(diagnostics,x="actual_RUL",y="predicted_RUL")
    st.line_chart(diagnostics.set_index("time_step")[["residual_steps"]])
    st.caption("Residual = prediction minus generated target. Positive values overestimate remaining life.")
    st.subheader("Simulated sensor trends")
    st.line_chart(view.set_index("time_step")[["temperature"]])
    st.line_chart(view.set_index("time_step")[["vibration","current"]])
    st.subheader("Anomaly flags")
    st.dataframe(view[view.anomaly])
    st.download_button("Export held-out predictions",df.to_csv(index=False),"held_out_predictions.csv","text/csv")

evidence_panel(extended_evaluate)
