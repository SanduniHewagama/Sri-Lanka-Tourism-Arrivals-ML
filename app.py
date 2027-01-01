import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Sri Lanka Tourist Arrivals Predictor",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.88;
        margin-top: 0.4rem;
    }
    .result-card {
        background: linear-gradient(135deg, #134e5e 0%, #71b280 100%);
        padding: 1.8rem;
        border-radius: 14px;
        text-align: center;
        color: white;
        margin: 1rem 0 1.5rem 0;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    .result-label {
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: 0.9;
    }
    .result-value {
        font-size: 3rem;
        font-weight: 800;
        margin: 0.3rem 0;
    }
    .result-sub {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model = joblib.load("tourism_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    countries = joblib.load("countries.pkl")
    defaults = joblib.load("feature_defaults.pkl")
    return model, model_columns, countries, defaults

model, model_columns, countries, defaults = load_artifacts()

month_names = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

st.markdown("""
    <div class="hero-box">
        <div class="hero-title">Sri Lanka Tourist Arrivals Predictor</div>
        <div class="hero-subtitle">
            Forecast monthly tourist arrivals by origin country using a tuned CatBoost Regressor
            trained on economic, weather, and hospitality capacity indicators.
        </div>
    </div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Model Algorithm", "CatBoost Regressor")
k2.metric("R² Score (Test)", "0.8810", "+0.2423 vs Baseline")
k3.metric("MAE", "2,312", "-1,961 vs Baseline", delta_color="inverse")
k4.metric("RMSE", "3,336", "-2,476 vs Baseline", delta_color="inverse")

st.divider()

st.sidebar.header("Prediction Parameters")
origin_country = st.sidebar.selectbox("Origin Country", countries)
year = st.sidebar.number_input("Year", min_value=2015, max_value=2030, value=2027)
month_name = st.sidebar.selectbox("Month", list(month_names.keys()), index=0)

st.sidebar.subheader("Economic & Capacity Indicators")
dollar_rate = st.sidebar.number_input(
    "USD / LKR Exchange Rate",
    min_value=100.0, max_value=500.0,
    value=float(round(defaults.get("dollarRate", 300.0), 2))
)
num_rooms = st.sidebar.number_input(
    "Registered Hotel Rooms",
    min_value=1000, max_value=150000,
    value=int(defaults.get("num_rooms", 55000))
)
air_fare = st.sidebar.number_input(
    "Air Passenger Fares Index",
    min_value=50.0, max_value=500.0,
    value=float(round(defaults.get("AirPassengerFaresIndex", 178.0), 2))
)

st.sidebar.subheader("Weather Conditions")
temp = st.sidebar.slider(
    "Mean Apparent Temp (°C)",
    min_value=15.0, max_value=42.0,
    value=float(round(defaults.get("apparent_temperature_mean_celcius", 30.0), 1))
)
rain = st.sidebar.slider(
    "Total Rainfall (mm)",
    min_value=0.0, max_value=100.0,
    value=float(min(100.0, round(defaults.get("rain_sum_mm", 5.0), 1)))
)

with st.sidebar.expander("Advanced Features (Optional)"):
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

predict_btn = st.sidebar.button("Predict Arrivals", type="primary", use_container_width=True)

def build_input(target_month_num):
    row = pd.DataFrame(0.0, index=[0], columns=model_columns)
    row["year"] = year
    row["month"] = target_month_num
    row["dollarRate"] = dollar_rate
    row["apparent_temperature_mean_celcius"] = temp
    row["sunshine_duration_seconds"] = sunshine
    row["rain_sum_mm"] = rain
    row["precipitation_hours"] = precip_hours
    row["num_establishments"] = num_establishments
    row["num_rooms"] = num_rooms
    row["AirPassengerFaresIndex"] = air_fare
    row["consumerPriceIndex"] = cpi
    country_col = f"originCountry_{origin_country}"
    if country_col in row.columns:
        row[country_col] = 1.0
    return row

selected_month_num = month_names[month_name]
prediction = model.predict(build_input(selected_month_num))[0]
predicted_count = max(0, int(round(prediction)))

st.markdown(f"""
    <div class="result-card">
        <div class="result-label">Estimated Monthly Arrivals</div>
        <div class="result-value">{predicted_count:,}</div>
        <div class="result-sub">{origin_country} &bull; {month_name} {year} &bull; USD/LKR {dollar_rate:.2f}</div>
    </div>
""", unsafe_allow_html=True)

st.subheader(f"12-Month Forecast Trend for {origin_country} ({year})")
monthly_preds = []
for m_name, m_num in month_names.items():
    p = model.predict(build_input(m_num))[0]
    monthly_preds.append({"Month": m_name[:3], "Estimated Arrivals": max(0, int(round(p)))})

chart_df = pd.DataFrame(monthly_preds).set_index("Month")
st.bar_chart(chart_df, color="#2c5364")

st.caption("CM4371 Machine Learning & Pattern Recognition | Built with CatBoost & Streamlit | Dataset: 750 cleaned records")