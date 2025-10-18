# 🏎️💨 CarDekho Price Prediction App

A **web-based application** to predict used car prices in India using machine learning. Powered by **LightGBM** and **Streamlit**, the app provides accurate price predictions based on car details and displays similar cars from the dataset for comparison.

---

## 🔹 Features

1. **Predict Selling Price**
   - Input car details: name, year, kilometers driven, fuel type, transmission, seller type, and ownership history.
   - Model outputs **predicted price** in ₹, with a bold, easy-to-read display.

2. **Interactive User Interface**
   - Sidebar for inputs.
   - Expander sections for advanced insights and model performance metrics.

3. **Advanced Feature Engineering**
   - Automatically calculates:
     - Car age
     - Price per km
     - Log-scaled km
     - Interaction features (age × km, price per km²)
     - Owner factor
     - Fuel-type average price

4. **Model Performance Metrics**
   - RMSE, MAE, R², Median Absolute Error, MSLE, SMAPE
   - Visual, concise, and easy to interpret.

5. **Search Similar Cars**
   - Find matching cars in the dataset by name and year.
   - View selling prices and features in a formatted table.

---

## 🛠️ Tech Stack

- **Python**  
- **Streamlit** (Web interface)  
- **LightGBM** (Gradient Boosting Regression)  
- **scikit-learn** (Preprocessing, Pipelines, Metrics)  
- **pandas & numpy** (Data manipulation)  

---

## ⚡ How It Works

1. **User Input**
   - Enter car details in the sidebar.
   - Optional: Enter price per km.

2. **Feature Processing**
   - Numerical features are **scaled**.
   - Categorical features are **one-hot encoded**.
   - Derived features like `car_age_sq`, `log_km`, `age_km_interaction`, and `fuel_avg_price` are automatically calculated.

3. **Prediction**
   - Model predicts log-transformed selling price.
   - Predicted price is converted back to **original scale**.

4. **Display**
   - Prediction is shown in **large green font** with a 💰 icon.
   - Expanders show model metrics and similar cars.

---

## 📊 Model Metrics (Test Set)

| Metric | Description |
|--------|-------------|
| RMSE (log) | Root Mean Squared Error of log-transformed prices |
| R² (log) | Coefficient of determination (log) |
| MAE (log) | Mean Absolute Error (log) |
| Median AE (log) | Median Absolute Error (log) |
| MSLE | Mean Squared Log Error |
| SMAPE | Symmetric Mean Absolute Percentage Error |

---

## 🎨 User Interface

- **Sidebar**: All input fields for the car details.
- **Prediction Section**: Displays predicted price prominently.
- **Expander Sections**:
  - Model performance metrics (charts and metrics)
  - Matching cars in the dataset with formatted selling prices.

---

## 💾 Dataset

- Dataset: `CAR DETAILS FROM CAR DEKHO.csv`  
- Columns: `name`, `year`, `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`  

> Note: The dataset is preprocessed to remove missing values and normalize categorical features.

---

## 🚀 Installation & Running the App

1. **Clone the repository**
```bash
git clone <repo_url>
cd car-dekho-price-prediction
```
2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the Streamlit app**
```bash
streamlit run app.py
```
