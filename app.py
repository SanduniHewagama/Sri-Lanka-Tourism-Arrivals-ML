import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Sri Lanka Tourist Arrivals Predictor",
    page_icon="🇱🇰",
    layout="centered"
)

# Load trained model and helper files
@st.cache_resource
def load_artifacts():
    model = joblib.load("tourism_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    countries = joblib.load("countries.pkl")
    defaults = joblib.load("feature_defaults.pkl")
    return model, model_columns, countries, defaults

model, model_columns, countries, defaults = load_artifacts()

st.title("🇱🇰 Sri Lanka Tourist Arrivals Predictor")
st.write(
    "Predict monthly tourist arrivals to Sri Lanka by origin country using a tuned "
    "**CatBoost Regressor** ($R^2 = 0.8810$)."
)

st.divider()

# Input columns
col1, col2 = st.columns(2)

month_names = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

with col1:
    origin_country = st.selectbox("Origin Country", countries)
    year = st.number_input("Year", min_value=2015, max_value=2030, value=2027)
    month_name = st.selectbox("Month", list(month_names.keys()), index=0)
    dollar_rate = st.number_input(
        "USD / LKR Exchange Rate",
        min_value=100.0, max_value=500.0,
        value=float(round(defaults.get("dollarRate", 300.0), 2))
    )

with col2:
    temp = st.number_input(
        "Mean Apparent Temperature (°C)",
        min_value=15.0, max_value=45.0,
        value=float(round(defaults.get("apparent_temperature_mean_celcius", 30.0), 2))
    )
    rain = st.number_input(
        "Total Rainfall (mm)",
        min_value=0.0, max_value=1000.0,
        value=float(round(defaults.get("rain_sum_mm", 5.0), 2))
    )
    num_rooms = st.number_input(
        "Total Registered Hotel Rooms",
        min_value=1000, max_value=150000,
        value=int(defaults.get("num_rooms", 55000))
    )
    air_fare = st.number_input(
        "Air Passenger Fares Index",
        min_value=50.0, max_value=500.0,
        value=float(round(defaults.get("AirPassengerFaresIndex", 178.0), 2))
    )

with st.expander("Advanced / Optional Features (pre-filled with dataset medians)"):
    sunshine = st.number_input(
        "Sunshine Duration (seconds)",
        value=float(round(defaults.get("sunshine_duration_seconds", 33000.0), 2))
    )
    precip_hours = st.number_input(
        "Precipitation Hours",
        value=float(round(defaults.get("precipitation_hours", 6.0), 2))
    )
    num_establishments = st.number_input(
        "Number of Establishments",
        value=int(defaults.get("num_establishments", 4500))
    )
    cpi = st.number_input(
        "Consumer Price Index (CPI)",
        value=float(round(defaults.get("consumerPriceIndex", 130.0), 2))
    )

if st.button("Predict Tourist Arrivals", type="primary", use_container_width=True):
    input_df = pd.DataFrame(0.0, index=[0], columns=model_columns)

    input_df["year"] = year
    input_df["month"] = month_names[month_name]
    input_df["dollarRate"] = dollar_rate
    input_df["apparent_temperature_mean_celcius"] = temp
    input_df["sunshine_duration_seconds"] = sunshine
    input_df["rain_sum_mm"] = rain
    input_df["precipitation_hours"] = precip_hours
    input_df["num_establishments"] = num_establishments
    input_df["num_rooms"] = num_rooms
    input_df["AirPassengerFaresIndex"] = air_fare
    input_df["consumerPriceIndex"] = cpi

    country_col = f"originCountry_{origin_country}"
    if country_col in input_df.columns:
        input_df[country_col] = 1.0

    prediction = model.predict(input_df)[0]
    predicted_count = max(0, int(round(prediction)))

    st.success(f"### Estimated Arrivals from {origin_country} ({month_name} {year}): **{predicted_count:,}**")
    st.caption("Model: Tuned CatBoost Regressor | Trained on Sri Lanka tourism dataset (750 records)")