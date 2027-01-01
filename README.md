# Sri Lanka Tourist Arrivals Prediction (CM4371)

A machine learning web application that predicts monthly tourist arrivals to Sri Lanka by origin country using economic, weather, and tourism-capacity indicators. Built and deployed as an individual continuous assessment for **CM4371 – Machine Learning & Pattern Recognition**.

## Project Links
- **GitHub Repository:** https://github.com/SanduniHewagama/Sri-Lanka-Tourism-Arrivals-ML
- **Published Dataset:** https://github.com/SanduniHewagama/Sri-Lanka-Tourism-Arrivals-ML/blob/main/sri_lanka_tourism_cleaned.csv
- **Public Deployment :** https://sri-lanka-tourism-arrivals-ml-6h3k5ndcjpgi8pbk7rwdnq.streamlit.app/

## Problem Statement
Tourism is a major contributor to Sri Lanka's foreign exchange earnings and local employment. Accurately forecasting monthly tourist arrivals from key source markets helps hotels, airlines, tour operators, and government agencies plan room capacity, staffing, and marketing campaigns more effectively.

## Dataset Summary (Data Card)
- **Context:** Local Sri Lankan tourism arrivals dataset
- **Source:** Compiled Sri Lankan tourism, economic, and weather records (raw file: `raw_tourism.csv`)
- **Size:** 750 rows × 13 columns (0 missing values after cleaning)
- **Target Variable:** `totalCount` (monthly tourist arrivals)
- **Preprocessing (`clean_data.py`):**
  - Stripped whitespace from column names and text fields
  - Removed duplicate rows
  - Converted `month` names (e.g., `January`, `February`) to numeric values (`1`–`12`)
  - Checked and handled missing values (0 missing values remaining)
  - Filtered out any negative `totalCount` records
- **Columns:**
  - `year` — Year of observation
  - `month` — Month of observation (1–12)
  - `originCountry` — Tourist country of origin
  - `totalCount` — Total monthly tourist arrivals *(target)*
  - `dollarRate` — USD/LKR exchange rate
  - `apparent_temperature_mean_celcius` — Mean apparent temperature (°C)
  - `sunshine_duration_seconds` — Sunshine duration (seconds)
  - `rain_sum_mm` — Total rainfall (mm)
  - `precipitation_hours` — Total precipitation hours
  - `num_establishments` — Number of registered tourism establishments
  - `num_rooms` — Total registered hotel rooms
  - `AirPassengerFaresIndex` — Air passenger fares index
  - `consumerPriceIndex` — Consumer Price Index (CPI)
- **Known Limitations:** Historical weather, economic, and capacity features do not capture sudden global crises, pandemics, visa policy changes, or geopolitical events.

## Model Selection, Tuning & Results
A **Linear Regression** model was trained as a baseline for comparison. A **CatBoost Regressor** (gradient boosting ensemble) was chosen as the complex model because it handles non-linear relationships and mixed numerical/categorical features effectively without heavy manual scaling. Hyperparameters were tuned using `GridSearchCV` (3-fold cross-validation, scoring = $R^2$) over `depth`, `learning_rate`, and `iterations`.

- **Best CatBoost Hyperparameters:** `{'depth': 6, 'iterations': 500, 'learning_rate': 0.1}`

| Model | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| Linear Regression (Baseline) | 4,272.26 | 5,812.14 | 0.6387 |
| **Tuned CatBoost Regressor** | **2,311.69** | **3,335.84** | **0.8810** |

The tuned CatBoost Regressor substantially outperforms the baseline, reducing MAE by nearly half and improving $R^2$ from **0.6387** to **0.8810**.

## Repository Structure
```text
├── raw_tourism.csv                # Original raw dataset
├── clean_data.py                  # Data cleaning and preprocessing script
├── sri_lanka_tourism_cleaned.csv  # Cleaned dataset used for training
├── train_model.py                 # Baseline & tuned CatBoost training script
├── tourism_model.pkl              # Saved tuned CatBoost model
├── model_columns.pkl              # Saved feature column order
├── countries.pkl                  # Saved list of origin countries
├── feature_defaults.pkl           # Saved feature medians for the web app
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── .gitignore                     # Ignored logs and cache files
└── README.md                      # Project documentation
```

## Setup & Run Instructions (Local Deployment)
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/SanduniHewagama/Sri-Lanka-Tourism-Arrivals-ML.git](https://github.com/SanduniHewagama/Sri-Lanka-Tourism-Arrivals-ML.git)
   cd Sri-Lanka-Tourism-Arrivals-ML
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* **Re-run data cleaning and model training:**
   ```bash
   python clean_data.py
   python train_model.py
   ```
4. **Run the Streamlit web application:**
   ```bash
   python -m streamlit run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`) in your browser to enter inputs and receive tourist arrival predictions.

## Author
- **Sanduni Hewagama - 224075K**  — BSc (Hons) in Information Technology, University of Moratuwa