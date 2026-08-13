import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import plotly.express as px

st.set_page_config(page_title="Network IDS",layout="wide")
st.title("🔐 Network Intrusion Detection System")
st.caption("Machine-learning demonstration for normal vs suspicious network sessions.")

rng=np.random.default_rng(42)
n=4000
df=pd.DataFrame({
    "duration":rng.exponential(2.0,n),
    "packets":rng.poisson(45,n),
    "bytes_sent":rng.lognormal(8.0,1.0,n),
    "failed_logins":rng.poisson(0.8,n)
})
signals=(df.bytes_sent>6000).astype(int)+(df.failed_logins>3).astype(int)+(df.packets>90).astype(int)
df["attack"]=(signals>=2).astype(int)

X=df.drop(columns="attack"); y=df.attack
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model=RandomForestClassifier(n_estimators=120,random_state=42).fit(Xtr,ytr)
pred=model.predict(Xte)

c1,c2,c3=st.columns(3)
c1.metric("Samples",len(df))
c2.metric("Detection Accuracy",f"{accuracy_score(yte,pred)*100:.2f}%")
c3.metric("Attack Rate",f"{y.mean()*100:.2f}%")

st.subheader("Traffic Distribution")
plot=df.copy()
plot["Class"]=plot.attack.map({0:"Normal",1:"Attack"})
st.plotly_chart(px.scatter(plot,x="packets",y="bytes_sent",color="Class"),use_container_width=True)

st.subheader("Confusion Matrix")
cm=confusion_matrix(yte,pred)
st.dataframe(pd.DataFrame(cm,index=["Actual Normal","Actual Attack"],
                          columns=["Predicted Normal","Predicted Attack"]),use_container_width=True)

st.subheader("Feature Importance")
imp=pd.DataFrame({"Feature":X.columns,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
st.plotly_chart(px.bar(imp,x="Importance",y="Feature",orientation="h"),use_container_width=True)

st.subheader("Test a Network Session")
a,b,c,d=st.columns(4)
duration=a.number_input("Duration",0.0,100.0,2.0)
packets=b.number_input("Packets",0,500,45)
bytes_sent=c.number_input("Bytes Sent",0.0,50000.0,3000.0)
failed=d.number_input("Failed Logins",0,20,0)
sample=pd.DataFrame([[duration,packets,bytes_sent,failed]],columns=X.columns)
result=model.predict(sample)[0]
prob=model.predict_proba(sample)[0][1]
st.success(f"Prediction: {'ATTACK / SUSPICIOUS' if result else 'NORMAL'} | Attack probability: {prob*100:.1f}%")
