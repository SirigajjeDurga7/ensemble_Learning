# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #ff9a9e 0%, #fad0c4 50%, #fad0c4 100%);
    background-attachment: fixed;
}


.box {
    background: rgba(255, 255, 255, 0.96);
    padding: 22px;
    border-radius: 18px;
    margin-bottom: 22px;
    box-shadow: 0px 8px 20px rgba(0,0,0,0.08);
}
.big-btn button {
    background-color: #7c3aed !important;
    color: white !important;
    border-radius: 12px !important;
    height: 3em !important;
    font-size: 18px !important;
}
h1, h2, h3, h4, h5, h6, p, label, span, div {
    color: #000000 !important;
}
.stRadio label, .stCheckbox label {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="Smart Loan Approval System", layout="centered")

#TITLE
st.markdown("""
<div class="box">
<h1 style="color:#000000;">Smart Loan Approval System</h1>
<p style="color:#111111;">
AI-based loan approval using a Stacking Ensemble Model
</p>
</div>
""", unsafe_allow_html=True)

#INPUT SECTION
st.markdown('<div class="box">', unsafe_allow_html=True)
st.subheader("📝 Enter Applicant Details")

applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan_amount = st.number_input("Loan Amount", min_value=0, value=100)
loan_term = st.number_input("Loan Amount Term (Months)", min_value=0, value=360)
credit_history = st.radio("Credit History", ["Yes", "No"], horizontal=True)
employment_status = st.selectbox("Employment Status", ["Salaried", "Self-Employed"])
property_area = st.selectbox("Property Area", ["Urban", "Semi-Urban", "Rural"])

st.markdown('</div>', unsafe_allow_html=True)

#DATA PREPARATION
@st.cache_data
def prepare_data():
    df = pd.read_csv('train_u6lujuX_CVtuZ9i.csv')
    df = df.drop('Loan_ID', axis=1)
    df['Loan_Status'] = df['Loan_Status'].map({'Y':1, 'N':0})
    
    numerical_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']

    # Impute missing values
    num_imputer = SimpleImputer(strategy='median')
    df[numerical_features] = num_imputer.fit_transform(df[numerical_features])
    
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[categorical_features] = cat_imputer.fit_transform(df[categorical_features])
    
    # One-hot encoding
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    X = df_encoded.drop('Loan_Status', axis=1)
    y = df_encoded['Loan_Status']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Define models
    lr = LogisticRegression(max_iter=1000)
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    
    stacking_model = StackingClassifier(
        estimators=[('lr', lr), ('dt', dt), ('rf', rf)],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5
    )
    
    # Train models
    stacking_model.fit(X_scaled, y)
    lr.fit(X_scaled, y)
    dt.fit(X_scaled, y)
    rf.fit(X_scaled, y)
    
    return X.columns.tolist(), scaler, stacking_model, lr, dt, rf

input_columns, scaler, stacking_model, lr, dt, rf = prepare_data()

#PREDICTION
st.markdown('<div class="box big-btn">', unsafe_allow_html=True)
if st.button("🔍 Check Loan Eligibility"):

    credit_val = 1 if credit_history == "Yes" else 0
    self_emp_val = 1 if employment_status == "Self-Employed" else 0
    prop_urban = 1 if property_area == "Urban" else 0
    prop_semi = 1 if property_area == "Semi-Urban" else 0

    # Map user input to match model features
    input_data = pd.DataFrame([[ 
        applicant_income, coapplicant_income, loan_amount, loan_term, credit_val,
        0, 0, 0, 0, 0, 0, self_emp_val, prop_semi, prop_urban
    ]], columns=input_columns)

    input_scaled = scaler.transform(input_data)

    # Base model predictions
    base_lr_pred = lr.predict(input_scaled)[0]
    base_dt_pred = dt.predict(input_scaled)[0]
    base_rf_pred = rf.predict(input_scaled)[0]

    #BASE MODEL CARDS
    st.subheader("📊 Base Model Predictions")
    st.markdown(f"""
<div style="display: flex; gap: 20px; margin-bottom:20px;">
    <div style="flex:1; padding:16px; border-radius:12px; text-align:center; box-shadow: 0 4px 12px rgba(0,0,0,0.25);background: #ffffff;">
        <h4>Logistic Regression</h4>
        <p style="font-size:24px;">{"✅ Approved" if base_lr_pred==1 else "❌ Rejected"}</p>
    </div>
    <div style="flex:1; padding:16px; border-radius:12px; text-align:center; box-shadow: 0 4px 12px rgba(0,0,0,0.25);background: #ffffff;">
        <h4>Decision Tree</h4>
        <p style="font-size:24px;">{"✅ Approved" if base_dt_pred==1 else "❌ Rejected"}</p>
    </div>
    <div style="flex:1; padding:16px; border-radius:12px; text-align:center; box-shadow: 0 4px 12px rgba(0,0,0,0.25);background: #ffffff;">
        <h4>Random Forest</h4>
        <p style="font-size:24px;">{"✅ Approved" if base_rf_pred==1 else "❌ Rejected"}</p>
    </div>
</div>
""", unsafe_allow_html=True)


    #STACKING MODEL
    stacking_pred = stacking_model.predict(input_scaled)[0]
    stacking_proba = stacking_model.predict_proba(input_scaled)[0][1] * 100

    st.subheader("🎯Final Stacking Model Prediction")
    if stacking_pred == 1:
        st.markdown(f"""
        <div style='background: linear-gradient(135deg,#dcfce7,#bbf7d0);
                    padding:18px;border-radius:14px;text-align:center;'>
            <h2 style='color:#065f46;'>Loan Approved</h2>
        </div>
        """, unsafe_allow_html=True)
        explanation = "Applicant shows strong repayment capability based on financial and credit profile."
    else:
        st.markdown(f"""
        <div style='background: linear-gradient(135deg,#fee2e2,#fecaca);
                    padding:18px;border-radius:14px;text-align:center;'>
            <h2 style='color:#7f1d1d;'>Loan Rejected</h2>
        </div>
        """, unsafe_allow_html=True)
        explanation = "Applicant has higher risk factors affecting loan repayment."

    # Confidence & business explanation
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.92);
        padding:16px;
        border-radius:12px;
        box-shadow:0 4px 12px rgba(0,0,0,0.08);
    ">
        <p>📈 <b>Confidence Score:</b> {stacking_proba:.2f}%</p>
        <p>⚙️ <b>Base Models Used:</b> Logistic Regression, Decision Tree, Random Forest</p>
        <p>💡 <b>Business Explanation:</b><br>
           <span style="margin-left:10px;">{explanation}</span>
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
