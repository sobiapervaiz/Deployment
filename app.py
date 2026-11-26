import joblib
import pandas as pd
import streamlit as st

# Load the model
@st.cache_resource
   def load_model():
     return joblib.load('Default Catboost.pkl')


   model = load_model()

st.title('Telecom Customer Churn Predictor')
st.write('Adjust customer details below to predict churn risk.')


# Create interactive inputs for recruiters

tenure=st.slider('Tenure(Months)',1,72,12)

monthly_charges=st.number_input('Monthly Charges ($)', 18.0,120.0,70.0)

Contract=st.selectbox('Contract Type',['Month-to-month', 'One year', 'Two year'])

# format inputs to match the model's exact training columns

input_data=pd.DataFrame({
    'Tenure Months':[tenure],
    'Monthly Charges':[monthly_charges],
    'Contract_One_year':[1 if Contract=='One year' else 0],
    'Contract_Two year':[1 if Contract=='Two year' else 0]
})

# predict and display the results

if st.button('Predict Churn Risk'):
    probability=model.predict_proba(input_data)[0][1]
    st.metric(label='Churn Probability', value=f'{probability:.1%}')
