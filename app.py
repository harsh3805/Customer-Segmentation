# app.py
import streamlit as st
import pandas as pd

df = pd.read_csv("segmented_customers.csv")

st.title("Customer Segmentation Dashboard")

st.write(df.head())
st.bar_chart(df['cluster'].value_counts())