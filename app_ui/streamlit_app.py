"""
Streamlit UI for churn prediction
"""
import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Churn Risk Predictor",
    page_icon="⚠️",
    layout="wide"
)

st.title("🎯 Customer Churn Risk Predictor")
st.markdown("*Predict which customers are at risk of churning and take proactive retention actions.*")

# API endpoint
API_URL = "http://localhost:8000"

# Sidebar for API connection
st.sidebar.title("⚙️ Settings")
api_status = st.sidebar.empty()

# Check API health
try:
    response = requests.get(f"{API_URL}/health", timeout=2)
    api_health = response.json()
    if api_health.get("status") == "ok":
        api_status.success("✓ API Connected")
    else:
        api_status.error("✗ API Error")
except:
    api_status.error("✗ API Not Reachable")

# Main form
col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Customer Information")
    
    customer_id = st.text_input("Customer ID", value="CUST001")
    gender = st.selectbox("Gender", ["Male", "Female"])
    age_senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
    senior_citizen = 1 if age_senior == "Yes" else 0
    
    st.subheader("👨‍👩‍👧‍👦 Family Status")
    partner = st.selectbox("Has Partner?", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

with col2:
    st.subheader("📞 Service Details")
    
    phone_service = st.selectbox("Phone Service?", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines?", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

# Service features
col1, col2 = st.columns(2)

with col1:
    st.subheader("🛡️ Add-on Services")
    online_security = st.selectbox("Online Security?", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup?", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection?", ["Yes", "No", "No internet service"])

with col2:
    st.subheader("🎬 Streaming Services")
    streaming_tv = st.selectbox("Streaming TV?", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies?", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support?", ["Yes", "No", "No internet service"])

# Contract & Billing
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Contract Details")
    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox("Paperless Billing?", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

with col2:
    st.subheader("💰 Charges")
    tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
    monthly_charges = st.slider("Monthly Charges ($)", min_value=0.0, max_value=150.0, value=65.0, step=1.0)
    total_charges = st.slider("Total Charges ($)", min_value=0.0, max_value=10000.0, value=780.0, step=100.0)

# Predict button
if st.button("🔮 Predict Churn Risk", type="primary"):
    
    # Prepare request
    request_data = {
        "customerid": customer_id,
        "gender": gender,
        "seniorcitizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "phoneservice": phone_service,
        "multiplelines": multiple_lines,
        "internetservice": internet_service,
        "onlinesecurity": online_security,
        "onlinebackup": online_backup,
        "deviceprotection": device_protection,
        "techsupport": tech_support,
        "streamingtv": streaming_tv,
        "streamingmovies": streaming_movies,
        "contract": contract,
        "paperlessbilling": paperless_billing,
        "paymentmethod": payment_method,
        "monthlycharges": monthly_charges,
        "totalcharges": total_charges
    }
    
    try:
        # Call API
        response = requests.post(f"{API_URL}/predict", json=request_data)
        
        if response.status_code == 200:
            result = response.json()
            
            # Display results
            st.markdown("---")
            st.subheader("📊 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                churn_score = result["churn_score"]
                st.metric("Churn Probability", f"{churn_score:.1%}")
            
            with col2:
                risk_level = result["risk_level"]
                color = "🔴" if risk_level == "HIGH" else "🟡" if risk_level == "MEDIUM" else "🟢"
                st.metric("Risk Level", f"{color} {risk_level}")
            
            with col3:
                prediction = "WILL CHURN" if result["churn_prediction"] == 1 else "WILL RETAIN"
                st.metric("Prediction", prediction)
            
            # Recommendations
            st.markdown("---")
            st.subheader("💡 Recommended Actions")
            
            if churn_score >= 0.7:
                st.warning("""
                **🚨 HIGH RISK - Immediate Action Required**
                - Assign premium retention specialist
                - Offer personalized discount/loyalty reward
                - Priority customer support
                - Consider contract upgrade incentive
                """)
                
                # Specific insights
                if contract == "Month-to-month":
                    st.info("💰 This customer is on month-to-month contract - PRIMARY RISK FACTOR")
                
                if tenure < 6:
                    st.info("⏱️ New customer with < 6 months tenure - SUPPORT ONBOARDING")
                
                if monthly_charges > 100:
                    st.info("💵 High monthly charges - CONSIDER BUNDLING OPTIONS")
                    
            elif churn_score >= 0.4:
                st.warning("""
                **⚠️ MEDIUM RISK - Proactive Engagement**
                - Outreach with retention offer
                - Highlight service benefits
                - Request feedback on satisfaction
                """)
            else:
                st.success("""
                **✅ LOW RISK - Standard Engagement**
                - Continue regular support
                - Monitor for changes
                - Upsell opportunities
                """)
        else:
            st.error(f"Prediction failed: {response.text}")
            
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Please start the API server.")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
    Customer Churn Prediction System • Powered by XGBoost & Streamlit
</div>
""", unsafe_allow_html=True)
