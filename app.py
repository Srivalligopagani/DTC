import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------

st.title("Diabetes Prediction using Decision Tree")

# ---------------------------------------------------

df = pd.read_csv("diabetes.csv")

X = df.drop("Outcome", axis=1)

y = df["Outcome"]

# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

# ---------------------------------------------------

pregnancies = st.number_input("Pregnancies")

glucose = st.number_input("Glucose")

blood_pressure = st.number_input("Blood Pressure")

skin_thickness = st.number_input("Skin Thickness")

insulin = st.number_input("Insulin")

bmi = st.number_input("BMI")

dpf = st.number_input("Diabetes Pedigree Function")

age = st.number_input("Age")

# ---------------------------------------------------

input_data = np.array([[
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    dpf,
    age
]])

# ---------------------------------------------------

prediction = model.predict(input_data)

# ---------------------------------------------------

if prediction[0] == 1:

    st.error("Person is Diabetic")

else:

    st.success("Person is Not Diabetic")