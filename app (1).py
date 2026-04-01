
import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Train and save the model and labels if they don't exist
# This block should ideally run only once to create the model files.
# For demonstration, it's placed here. In a real app, these would be pre-existing.

try:
    model = joblib.load('iris_model.pkl')
    labels = joblib.load('labels.pkl')
except FileNotFoundError:
    # This part would typically be handled outside the app for production
    # or the app would expect pre-existing files.
    # For this Colab environment, we ensure the files are created if missing.
    st.write("Model files not found. Training a new model...")
    iris = load_iris()
    X, y = iris.data, iris.target
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    labels = iris.target_names
    joblib.dump(model, 'iris_model.pkl')
    joblib.dump(labels, 'labels.pkl')
    st.write("Model trained and saved successfully!")

st.title("🌸 Iris Flower Classifier")
st.write("Slide the bars to match the flower measurements.")

# Sidebar for inputs
sepal_l = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
sepal_w = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
petal_l = st.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
petal_w = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Prediction logic
input_data = np.array([[sepal_l, sepal_w, petal_l, petal_w]])
prediction = model.predict(input_data)
predicted_species = labels[prediction[0]]

st.header(f"The model predicts: **{predicted_species.upper()}**")
