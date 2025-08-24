# # app.py

# import streamlit as st
# import pandas as pd
# import joblib
# import os

# # Set page configuration
# st.set_page_config(page_title="Farmer Suicide Risk Prediction", layout="centered")

# # Load the trained model
# try:
#     model = joblib.load("suicide_risk_model.pkl")
# except FileNotFoundError:
#     st.error("Error: The 'suicide_risk_model.pkl' file was not found. Please ensure it is in the same directory.")
#     st.stop()

# # Set the title and description for the app
# st.title("🌾 Farmer Suicide Risk Prediction")
# st.markdown("Enter the farmer's data below to predict the risk of suicide.")

# # Create input fields for user data
# st.subheader("Input Features")

# # Create input widgets
# with st.container():
#     col1, col2 = st.columns(2)
#     with col1:
#         yield_val = st.number_input("Crop Yield", min_value=0.0, value=500.0)
#         rainfall_anomaly_val = st.number_input("Rainfall Anomaly", value=-200.0, format="%.2f")
#         temp_anomaly_val = st.number_input("Temperature Anomaly", value=5.0, format="%.2f")
    
#     with col2:
#         loan_amount_val = st.number_input("Loan Amount", min_value=0.0, value=150000.0)
#         debt_ratio_val = st.number_input("Debt Ratio (%)", min_value=0.0, max_value=100.0, value=85.0)
#         insurance_coverage_val = st.number_input("Insurance Coverage (%)", min_value=0.0, max_value=100.0, value=10.0)

# # Prediction button
# if st.button("Predict Risk"):
#     # Create a DataFrame from user inputs
#     user_data = pd.DataFrame([[
#         yield_val,
#         rainfall_anomaly_val,
#         temp_anomaly_val,
#         loan_amount_val,
#         debt_ratio_val,
#         insurance_coverage_val
#     ]], columns=["Yield", "Rainfall_Anomaly", "Temperature_Anomaly", "LoanAmount", "DebtRatio", "InsuranceCoverage"])
    
#     # Make a prediction
#     prediction = model.predict(user_data)
    
#     # Display the result
#     st.markdown("---")
#     if prediction[0] == 1:
#         st.error("###  Predicted Risk: High Risk")
#         st.write("The model predicts a high risk of suicide based on the provided data.")
#     else:
#         st.success("###  Predicted Risk: Low Risk")
#         st.write("The model predicts a low risk of suicide based on the provided data.")
                                            
# api.py
import pandas as pd
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS # Used to handle CORS issues for web requests

# Initialize the Flask app and enable CORS
app = Flask(__name__)
CORS(app)

# Load your pre-trained model
try:
    model = joblib.load("suicide_risk_model.pkl")
except FileNotFoundError:
    model = None
    print("Model file not found. Please ensure 'suicide_risk_model.pkl' is in the same directory.")

@app.route('/predict', methods=['POST'])
def predict_risk():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    # Get data from the POST request
    data = request.get_json(force=True)
    
    # Extract the features in the correct order
    features = [
        data['yield'],
        data['rainfall_anomaly'],
        data['temperature_anomaly'],
        data['loan_amount'],
        data['debt_ratio'],
        data['insurance_coverage']
    ]
    
    # Create a DataFrame for the model
    input_data = pd.DataFrame([features], columns=["Yield", "Rainfall_Anomaly", "Temperature_Anomaly", "LoanAmount", "DebtRatio", "InsuranceCoverage"])
    
    # Make the prediction
    prediction = model.predict(input_data)
    prediction_label = "High Risk" if prediction[0] == 1 else "Low Risk"
    
    # Return the prediction as a JSON response
    return jsonify({
        'prediction': int(prediction[0]),
        'risk_level': prediction_label
    })

if __name__ == '__main__':
    # Run the Flask app on a local server
    app.run(port=5000, debug=True)