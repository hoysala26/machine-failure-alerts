from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

model_path = Path(__file__).with_name("machine_failure_model.joblib")
saved_model = joblib.load(model_path)

st.title("Machine Failure Alerts")

with st.form("machine_reading"):
    air_temp = st.number_input("Air temperature (K)", value=305.0)
    process_temp = st.number_input("Process temperature (K)", value=315.0)
    speed = st.number_input("Rotational speed (rpm)", value=1350)
    torque = st.number_input("Torque (Nm)", value=55.0)
    tool_wear = st.number_input("Tool wear (min)", value=210)

    submitted = st.form_submit_button("Check machine reading")

if submitted:
    reading = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }])

    reading = reading[saved_model["feature_columns"]]
    failure_score = saved_model["model"].predict_proba(reading)[0, 1]
    threshold = saved_model["threshold"]

    st.metric("Failure score", f"{failure_score:.2%}")
    st.write(f"Alert threshold: {threshold:.2%}")

    if failure_score >= threshold:
        st.warning("Send a maintenance alert")
    else:
        st.info("No alert")