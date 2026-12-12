"""Streamlit demo. Runs on its own, without the API."""
import altair as alt
import pandas as pd
import streamlit as st

from turboguard.data import USEFUL, features, read
from turboguard.monitor import Monitor
from turboguard.rag import Retriever
from turboguard.train import ARTIFACTS, main

st.set_page_config(page_title="TurboGuard", layout="wide")
st.title("TurboGuard: turbofan health monitoring")


@st.cache_resource
def load():
    if not (ARTIFACTS / "model.joblib").exists():  # first start on a fresh host
        main()
    return Monitor(), Retriever(), read("test")


monitor, retriever, test = load()
unit = st.sidebar.selectbox("Engine", sorted(test["unit"].unique()), index=33)
engine = test[test["unit"] == unit].reset_index(drop=True)
cycle = st.sidebar.slider("Replay up to cycle", 1, len(engine), len(engine))
seen = engine.iloc[:cycle]
result = monitor.score(seen)

a, b, c = st.columns(3)
a.metric("Remaining useful life (cycles)", result["rul"])
b.metric("Status", result["severity"])
c.metric("Anomaly", "yes" if result["anomaly"] else "no")

st.subheader("Predicted remaining life over time")
st.line_chart(pd.DataFrame({"RUL": monitor.rul.predict(features(seen))}, index=seen["cycle"]))
sensor = st.selectbox("Sensor", USEFUL, index=USEFUL.index("s11"))
st.altair_chart(alt.Chart(seen).mark_line().encode(x="cycle", y=alt.Y(sensor, scale=alt.Scale(zero=False))),
                use_container_width=True)
st.subheader("Why this prediction (SHAP)")
st.dataframe(pd.DataFrame(result["top_factors"]), hide_index=True)

st.subheader("Ask the maintenance notes")
if question := st.text_input("Question", placeholder="What should I check when HPC efficiency drops?"):
    reply = retriever.answer(question)
    st.write(reply["answer"])
    st.caption("Sources: " + "; ".join(reply["sources"]))
