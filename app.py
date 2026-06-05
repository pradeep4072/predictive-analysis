import streamlit as st # type: ignore
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet # type: ignore

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Predictive Analytics Dashboard", layout="wide")

st.title("📊 Predictive Analytics Dashboard (Auto Dataset)")

# =========================
# AUTO LOAD DATASET
# =========================
file_path = r"C:\Users\Vignesh\OneDrive\Pictures\Desktop\predictive analysis project\sales_data.csv"

# If your file name is different, change only above path

try:
    df = pd.read_csv(file_path, encoding="latin1")
    st.success("✅ Dataset loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

# =========================
# SHOW DATA
# =========================
st.subheader("📌 Raw Data Preview")
st.write(df.head())

# =========================
# VALIDATE COLUMNS
# =========================
if 'Order Date' not in df.columns or 'Sales' not in df.columns:
    st.error("❌ Dataset must contain 'Order Date' and 'Sales' columns")
    st.stop()

# =========================
# PREPROCESSING
# =========================
df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
df = df[['Order Date', 'Sales']].dropna()
df = df.sort_values('Order Date')

# Prophet format
data = df.rename(columns={'Order Date': 'ds', 'Sales': 'y'})

# =========================
# KPI METRICS
# =========================
st.subheader("📊 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Sales", f"{df['Sales'].sum():,.2f}")
col2.metric("Average Sales", f"{df['Sales'].mean():,.2f}")
col3.metric("Records", len(df))

# =========================
# MODEL TRAINING
# =========================
st.subheader("🤖 Training Model")

model = Prophet()
model.fit(data)

# =========================
# FORECAST
# =========================
future_days = st.slider("📅 Forecast Days", 7, 90, 30)

future = model.make_future_dataframe(periods=future_days)
forecast = model.predict(future)

# =========================
# FORECAST OUTPUT
# =========================
st.subheader("📈 Forecast Data")
st.write(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

# =========================
# PLOT
# =========================
st.subheader("📊 Forecast Graph")
fig1 = model.plot(forecast)
st.pyplot(fig1)

# =========================
# COMPONENTS
# =========================
st.subheader("📉 Trend & Seasonality")
fig2 = model.plot_components(forecast)
st.pyplot(fig2)

# =========================
# DOWNLOAD
# =========================
csv = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(index=False)

st.download_button(
    label="📥 Download Forecast Data",
    data=csv,
    file_name="forecast_results.csv",
    mime="text/csv"
)