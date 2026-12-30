"""Web page for the project. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from predict import check

st.title("Cyberbullying Detection Using Deep Learning")
message = st.text_area("Enter a social media message")

if st.button("Check message"):
    result, reason = check(message)
    show = {"BULLYING": st.error, "NOT BULLYING": st.success}.get(result, st.warning)
    show(f"{result}: {reason}")

st.subheader("Model comparison (test data)")
st.dataframe(pd.read_csv("models/results.csv"), hide_index=True)