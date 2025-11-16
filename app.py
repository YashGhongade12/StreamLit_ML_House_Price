import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# 1️⃣ Create a sample dataset
# -------------------------------
data = {
    'housing_median_age': [20, 30, 15, 45, 25, 35, 40, 22, 28, 50],
    'total_rooms': [3000, 4000, 1500, 4500, 2000, 3500, 2800, 2200, 3200, 4100],
    'total_bedrooms': [500, 700, 300, 800, 400, 600, 550, 420, 480, 750],
    'median_income': [4.5, 6.2, 3.8, 8.1, 4.0, 5.5, 6.0, 4.8, 5.2, 7.0],
    'median_house_value': [250000, 350000, 200000, 500000, 220000, 300000, 340000, 260000, 310000, 420000]
}

df = pd.DataFrame(data)

# -------------------------------
# 2️⃣ Train the model
# -------------------------------
X = df[['housing_median_age', 'total_rooms', 'total_bedrooms', 'median_income']]
y = df['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# 3️⃣ Streamlit UI
# -------------------------------
st.set_page_config(page_title="Gurgaon House Price Predictor", page_icon="🏠", layout="centered")

# Background color (soft blue)
st.markdown(
    """
    <style>
        .main {
            background-color: #E3F2FD;
            padding: 20px;
            border-radius: 10px;
        }
        h1 {
            color: #1565C0;
            text-align: center;
        }
        .stButton>button {
            background-color: #1976D2;
            color: white;
            font-size: 18px;
            border-radius: 8px;
            padding: 8px 24px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("<h1>🏡 Gurgaon House Price Prediction</h1>", unsafe_allow_html=True)

st.write("Fill the details below and click **Predict** to get estimated price:")

# User inputs
age = st.number_input("🏠 Housing Median Age", min_value=1, max_value=100, value=30)
rooms = st.number_input("🛏 Total Rooms", min_value=100, max_value=10000, value=3000)
bedrooms = st.number_input("🛌 Total Bedrooms", min_value=50, max_value=2000, value=500)
income = st.number_input("💰 Median Income (in 10,000s)", min_value=1.0, max_value=15.0, value=5.0)

# Predict button
if st.button("🔮 Predict"):
    input_data = pd.DataFrame({
        'housing_median_age': [age],
        'total_rooms': [rooms],
        'total_bedrooms': [bedrooms],
        'median_income': [income]
    })

    predicted_price = model.predict(input_data)[0]
    st.success(f"🏠 **Estimated Price: ₹ {predicted_price:,.2f}**")
