
import pandas as pd
import streamlit as st

@st.cache_data
def load_data(file_path="data/telecom_churn.csv"):
    df = pd.read_csv(file_path)

    # Remove unnecessary spaces in column names
    df.columns = df.columns.str.strip()

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )
    return df


