"""Local demo for Industrial Predictive Maintenance."""
import streamlit as st
from common import json_ready
from predictive_maintenance import run

st.set_page_config(page_title="Industrial Predictive Maintenance",layout="wide")
st.title("Industrial Predictive Maintenance")
st.caption("Synthetic data | Educational business case | Human review")
st.info("Prioritize industrial asset inspections using synthetic sensor data and machine learning.")
use_llm=st.sidebar.checkbox("Use configured local Ollama model",disabled=not False)
if st.button("Run evaluation",type="primary"):
    try:
        with st.spinner("Running the demo"):
            result=json_ready(run(use_llm=use_llm))
        st.subheader("Evaluation")
        st.json(result["evaluation"])
        st.subheader("Decision support")
        st.write(result["decision"])
        with st.expander("Full example outputs"):
            st.json(result)
    except Exception as exc:
        st.error(str(exc))
