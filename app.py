import streamlit as st
import pandas as pd
from  sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from tensorflow.keras.models import load_model
import pickle


with open('gender_encoded.pkl','rb') as gfile:
    label_encoder = pickle.load(gfile)

with open('geography_encoded.pkl','rb') as grfile:
    onehot_encoder = pickle.load(grfile)

with open('std_scaler.pkl','rb') as sfile:
    std_scaler = pickle.load(sfile)

churn_predict_model = load_model('churn_predictor.h5')

#Streamlit 
st.title("Customer Churn Prediction")

#user input
geography = st.selectbox('Geography',onehot_encoder.categories_[0])
gender  = st.selectbox('Gender',label_encoder.classes_)
age = st.slider('Age',18,90)
balance = st.number_input('Balance Amount')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure',0,10)
num_of_products = st.slider('Number of Products',1,4)
has_card = st.selectbox('Has Credit Card',[0,1])
is_active_member = st.selectbox('Is Active Member',[0,1])


input_df = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geography_encoded = onehot_encoder.transform([[geography]]).toarray()
geo_df = pd.DataFrame(geography_encoded,columns=onehot_encoder.get_feature_names_out(['Geography']))

input_data = pd.concat([input_df.reset_index(drop = True),geo_df],axis= 1)

input_data_scaled = std_scaler.transform(input_data)
churn_predicted =  churn_predict_model.predict(input_data_scaled)
churn_predicted_prob = churn_predicted[0][0]


st.write(f'Churn Probability: {churn_predicted_prob:.2f}')

if churn_predicted_prob > 0.5:
    st.write('The customer is likely to churn.')
else:
    st.write('The customer is not likely to churn.')