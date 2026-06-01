import streamlit as st
import ai_model
import pandas as pd

st.set_page_config(page_title="Water Quality Monitor", page_icon="💧")
st.title("💧 AI Water Quality Monitor")

col1, col2 = st.columns(2)
ph = col1.number_input("pH Level", 0.0, 14.0, 7.0)
turb = col1.number_input("Turbidity (NTU)", 0.0, 100.0, 2.0)
temp = col2.number_input("Temperature (°C)", 0.0, 50.0, 20.0)
dox = col2.number_input("Dissolved Oxygen (mg/L)", 0.0, 20.0, 8.0)

if st.button("🔍 Analyze Water"):
    label, score, reasons = ai_model.rule_based_predict(ph, turb, temp, dox)
    ml_label = ai_model.ml_predict(ph, turb, temp, dox)

    color = {"Safe": "green", "Moderate": "orange", "Unsafe": "red"}[label]
    st.markdown(f"### <span style='color:{color}'>Prediction: {label}</span>", unsafe_allow_html=True)
    st.info(f"ML Model Agrees: **{ml_label}**")

    st.subheader("Why this result?")
    for r in reasons:
        st.write(f"• {r}")

    st.bar_chart(pd.DataFrame({
        "Your Sample": [ph, turb, temp, dox],
        "Ideal Safe": [7.5, 5, 25, 8]
    }, index=["pH", "Turbidity", "Temp", "DO"]))

st.divider()
st.subheader("📜 Test History")
try:
    df = pd.read_csv("results.csv")
    st.dataframe(df.tail(10), use_container_width=True)
except FileNotFoundError:
    st.caption("No tests recorded yet.")