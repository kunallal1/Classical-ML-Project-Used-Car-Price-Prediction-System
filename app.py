# my code
# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, median_absolute_error, mean_squared_log_error

# -------------------------------
# 1. LOAD OR TRAIN MODEL
# -------------------------------
@st.cache_resource
def load_model():
    df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
    df.dropna(inplace=True)

    # Standardize categorical columns
    categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner']
    for col in categorical_cols:
        df[col] = df[col].str.strip().str.lower()

    # Normalize owner field
    owner_mapping = {
        'first owner': 'first owner',
        'second owner': 'second owner',
        'third owner': 'third owner',
        'fourth owner': 'fourth & above owner',
        'fourth & above owner': 'fourth & above owner',
        'test drive car': 'test drive car'
    }
    df['owner'] = df['owner'].map(owner_mapping)

    # ---------------- Feature Engineering ----------------
    df['car_age'] = 2025 - df['year']
    df['price_per_km'] = df['selling_price'] / (df['km_driven'] + 1)

    # Owner factor
    owner_factor = {
        'first owner': 1.0,
        'second owner': 0.9,
        'third owner': 0.8,
        'fourth & above owner': 0.7,
        'test drive car': 0.85
    }
    df['owner_factor'] = df['owner'].map(owner_factor)

    # Non-linear / interaction features
    df['car_age_sq'] = df['car_age'] ** 2
    df['log_km'] = np.log1p(df['km_driven'])
    df['price_per_km_sq'] = df['price_per_km'] ** 2
    df['age_km_interaction'] = df['car_age'] * df['km_driven']

    # Fuel popularity feature
    fuel_avg_price = df.groupby('fuel')['selling_price'].mean().to_dict()
    df['fuel_avg_price'] = df['fuel'].map(fuel_avg_price)

    # Features & target
    X = df.drop(['selling_price', 'name', 'year'], axis=1)
    y = np.log1p(df['selling_price'])

    numeric_features = [
        'km_driven', 'car_age', 'price_per_km', 'owner_factor',
        'car_age_sq', 'log_km', 'price_per_km_sq', 'fuel_avg_price', 'age_km_interaction'
    ]
    categorical_features = ['fuel','seller_type','transmission','owner']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_features)
    ])

    lgb_model = lgb.LGBMRegressor(
        objective='regression',
        metric='rmse',
        learning_rate=0.05,
        n_estimators=500,
        max_depth=10,
        num_leaves=31,
        random_state=42
    )

    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', lgb_model)])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)

    return pipeline, X_test, y_test, df, owner_factor, fuel_avg_price

pipeline, X_test, y_test, df_full, owner_factor, fuel_avg_price = load_model()

# -------------------------------
# 2. STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="CarDekho Price Prediction", layout="wide")
st.title("🏎️💨 CarDekho Price Prediction")

st.sidebar.header("Input Car Details")

def user_input_features():
    name = st.sidebar.text_input("Car Name", "")
    
    year = st.sidebar.number_input("Year of Manufacture", 1990, 2025, value=1990, step=1)
    km_driven = st.sidebar.number_input("Kilometers Driven", 0, 500000, value=0, step=100)
    price_per_km = st.sidebar.number_input("Price per km (Optional)", 0.0, 1000.0, value=0.0, step=0.1)

    fuel = st.sidebar.selectbox("Fuel Type", ['', 'petrol','diesel','cng','lpg','electric'])
    seller_type = st.sidebar.selectbox("Seller Type", ['', 'individual','dealer','trustmark dealer'])
    transmission = st.sidebar.selectbox("Transmission", ['', 'manual','automatic'])
    owner_options = ['', 'first owner','second owner','third owner','fourth & above owner','test drive car']
    owner = st.sidebar.selectbox("Owner", owner_options)

    # Skip prediction if required inputs are missing
    if name == "" or fuel == "" or seller_type == "" or transmission == "" or owner == "":
        return None, name, year

    # Prepare dataframe
    car_age = 2025 - year
    owner_factor_input = owner_factor[owner]
    car_age_sq = car_age ** 2
    log_km = np.log1p(km_driven)
    price_per_km_sq = price_per_km ** 2
    age_km_interaction = car_age * km_driven
    fuel_avg_price_input = fuel_avg_price.get(fuel, price_per_km)

    data = {
        'km_driven': km_driven,
        'car_age': car_age,
        'price_per_km': price_per_km,
        'owner_factor': owner_factor_input,
        'car_age_sq': car_age_sq,
        'log_km': log_km,
        'price_per_km_sq': price_per_km_sq,
        'age_km_interaction': age_km_interaction,
        'fuel_avg_price': fuel_avg_price_input,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner
    }
    features = pd.DataFrame(data, index=[0])
    return features, name, year

input_df, input_name, input_year = user_input_features()

# -------------------------------
# 3. PREDICTION & METRICS (only if input filled)
# -------------------------------
if input_df is not None:
    # Prediction
    y_pred_log = pipeline.predict(input_df)
    y_pred = np.expm1(y_pred_log)[0]

    st.markdown("### 💰 Predicted Selling Price")
    st.markdown(f"<h1 style='color:green; font-size:50px; font-weight:bold'>₹ {y_pred:,.0f}</h1>", unsafe_allow_html=True)

    # Model metrics
    y_test_pred_log = pipeline.predict(X_test)
    y_test_orig = np.expm1(y_test)
    y_test_pred_orig = np.expm1(y_test_pred_log)

    def smape(y_true, y_pred):
        return 100/len(y_true) * np.sum(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred)))

    with st.expander("📊 Model Performance on Test Set", expanded=True):
        col1, col2, col3 = st.columns(3)
        col1.metric("🔹 RMSE (log)", f"{np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.3f}")
        col1.metric("📈 R² (log)", f"{r2_score(y_test, y_test_pred_log):.3f}")
        
        col2.metric("📉 MAE (log)", f"{mean_absolute_error(y_test, y_test_pred_log):.3f}")
        col2.metric("🟢 Median AE (log)", f"{median_absolute_error(y_test, y_test_pred_log):.3f}")
        
        col3.metric("💹 MSLE", f"{mean_squared_log_error(y_test_orig, y_test_pred_orig):.3f}")
        col3.metric("⚡ SMAPE (%)", f"{smape(y_test_orig, y_test_pred_orig):.2f}")

    # Matching cars
    if input_name != "":
        matching_cars = df_full[
            df_full['name'].str.contains(input_name, case=False, na=False) &
            (df_full['year'] == input_year)
        ]
        with st.expander("🔍 Matching Cars in Dataset"):
            if not matching_cars.empty:
                st.dataframe(matching_cars.style.format({"selling_price": "₹ {:,.0f}"}))
            else:
                st.info("No matching cars found in the dataset for this name and year.")
else:
    st.info("Please fill in all required fields to see the prediction.")
