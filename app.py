import streamlit as st
import numpy as np
import pandas as pd
import pickle
import random
import time
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Header and Title
st.header('Air Quality Prediction Using Machine Learning')

st.subheader('AIR QUALITY')

st.image('image.jpg')

# Load model
with open('Air_1.pkl', 'rb') as f:
    model = pickle.load(f)

# Load Data 
data = pd.read_csv(r"city_day.csv")

# Sidebar for user input
st.sidebar.header('Air Quality Check of Ahemdabad')

all_values = []

# Get user input for each feature (from columns 2 to second-last)
for i in data.iloc[:,2:-7]:
    min_value, max_value = data[i].agg([min, max])
    var = st.sidebar.slider(f'Select {i} value', int(min_value), int(max_value), 
                            random.randint(int(min_value), int(max_value)))
    all_values.append(var)

# Reshape input for model
final_value = np.array([all_values])


# Progress bar animation
random.seed(154)
progress_bar = st.progress(0)
placeholder = st.empty()
placeholder.subheader('Air Quality Prediction')
place = st.empty()
place.image('https://www.unicef.org/cambodia/sites/unicef.org.cambodia/files/aqi.gif', width=200)

for i in range(100):
    time.sleep(0.01)
    progress_bar.progress(i + 1)

# Make prediction
ans = model.predict(final_value)[0]
aqi = round(ans)

# Display AQI and Category
if aqi <= 50:
    st.success(f"AQI: {aqi} — Good 🌿")
elif aqi <= 100:
    st.info(f"AQI: {aqi} — Satisfactory 🙂")
elif aqi <= 200:
    st.warning(f"AQI: {aqi} — Moderate 😐")
elif aqi <= 300:
    st.warning(f"AQI: {aqi} — Poor 😷")
elif aqi <= 400:
    st.error(f"AQI: {aqi} — Very Poor 🤢")
else:
    st.error(f"AQI: {aqi} — Severe 💀")

