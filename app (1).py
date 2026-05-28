import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("airline_model.pkl")

# Load dataset for dropdown options
df = pd.read_csv("airpassanger.csv")

# Features used during training
features = model.feature_names_in_

st.title("✈ Airline Passenger Satisfaction Prediction")

st.write("Enter passenger details below")

input_data = {}

for col in features:

    if col == "Gender":
        input_data[col] = st.selectbox(col, ["Male","Female"])

    elif col == "Customer Type":
        input_data[col] = st.selectbox(col, ["Loyal Customer","disloyal Customer"])

    elif col == "Type of Travel":
        input_data[col] = st.selectbox(col, ["Business travel","Personal Travel"])

    elif col == "Class":
        input_data[col] = st.selectbox(col, ["Eco","Eco Plus","Business"])

    elif df[col].dtype == "object":
        input_data[col] = st.selectbox(col, df[col].unique())

    # rating features (1-5)
    elif col in [
        'Inflight wifi service',
        'Departure/Arrival time convenient',
        'Ease of Online booking',
        'Gate location',
        'Food and drink',
        'Online boarding',
        'Seat comfort',
        'Inflight entertainment',
        'On-board service',
        'Leg room service',
        'Baggage handling',
        'Checkin service',
        'Inflight service',
        'Cleanliness'
    ]:
        input_data[col] = st.slider(col,1,5)

    # numeric columns
    else:
        input_data[col] = st.number_input(
            col,
            float(df[col].min()),
            float(df[col].max())
        )

# Convert input to dataframe
input_df = pd.DataFrame([input_data])

# Encode categorical columns same as training
for col in input_df.select_dtypes(include="object").columns:
    input_df[col] = input_df[col].astype("category").cat.codes

# Ensure correct feature order
input_df = input_df[features]

if st.button("Predict"):

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.success("Passenger is Satisfied 😊")
    else:
        st.error("Passenger is Not Satisfied 😞")