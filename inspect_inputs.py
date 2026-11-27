```python
import streamlit as st
import pandas as pd
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="StressSense",
    page_icon="🧠",
    layout="wide"
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = joblib.load("models/stress_model.pkl")


# =========================================================
# TITLE
# =========================================================

st.title("🧠 StressSense")

st.subheader(
    "AI-Based Personalized Stress Monitoring and Intervention System"
)

st.write(
    "Enter your academic, lifestyle, and emotional information "
    "to predict your current stress level."
)


# =========================================================
# ACADEMIC INFORMATION
# =========================================================

st.header("📚 Academic Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=19,
        max_value=24,
        value=21,
        step=1
    )

    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0,
        max_value=9,
        value=5,
        step=1
    )

    class_attendance = st.number_input(
        "Class Attendance (%)",
        min_value=40,
        max_value=99,
        value=75,
        step=1
    )

    tuition = st.selectbox(
        "Tuition",
        ["No", "Yes"]
    )

with col2:
    exam_frequency = st.number_input(
        "Exam Frequency",
        min_value=1,
        max_value=9,
        value=5,
        step=1
    )

    assignment_load = st.number_input(
        "Assignment Load",
        min_value=1,
        max_value=9,
        value=5,
        step=1
    )

    university_type = st.selectbox(
        "University Type",
        [
            "National University",
            "Private University",
            "Public University"
        ]
    )


# =========================================================
# LIFESTYLE INFORMATION
# =========================================================

st.header("🌱 Lifestyle Information")

col1, col2 = st.columns(2)

with col1:
    sleep_hours = st.number_input(
        "Sleep Hours per Day",
        min_value=4,
        max_value=9,
        value=7,
        step=1
    )

    physical_exercise = st.selectbox(
        "Physical Exercise",
        ["Yes", "No"]
    )

    social_media_use = st.number_input(
        "Social Media Use (Hours per Day)",
        min_value=0,
        max_value=7,
        value=3,
        step=1
    )

with col2:
    screen_time = st.number_input(
        "Screen Time (Hours per Day)",
        min_value=1,
        max_value=11,
        value=5,
        step=1
    )

    family_income_level = st.selectbox(
        "Family Income Level",
        ["Low", "Medium", "High"]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )


# =========================================================
# EMOTIONAL AND SOCIAL INFORMATION
# =========================================================

st.header("💭 Emotional and Social Information")

col1, col2 = st.columns(2)

with col1:
    peer_pressure = st.slider(
        "Peer Pressure Level",
        min_value=1,
        max_value=9,
        value=5,
        step=1
    )

    family_support = st.slider(
        "Family Support Level",
        min_value=1,
        max_value=9,
        value=5,
        step=1
    )

with col2:
    anxiety_level = st.slider(
        "Anxiety Level",
        min_value=1,
        max_value=9,
        value=5,
        step=1
    )


# =========================================================
# PREDICTION
# =========================================================

st.divider()

if st.button("🔍 Predict My Stress Level", use_container_width=True):

    # Create input dictionary using the exact feature names
    # used during model training.

    user_data = {
        "Age": age,
        "Gender": gender,
        "Study_Hours": study_hours,
        "Class_Attendance": class_attendance,
        "Tuition": tuition,
        "Exam_Frequency": exam_frequency,
        "Assignment_Load": assignment_load,
        "Sleep_Hours": sleep_hours,
        "Physical_Exercise": physical_exercise,
        "Social_Media_Use": social_media_use,
        "Screen_Time": screen_time,
        "Family_Income_Level": family_income_level,
        "Peer_Pressure": peer_pressure,
        "Family_Support": family_support,
        "Anxiety_Level": anxiety_level,
        "University_Type": university_type
    }

    # Convert user input into a one-row DataFrame
    input_data = pd.DataFrame([user_data])

    # Predict using the trained ML pipeline
    prediction = model.predict(input_data)[0]

    # =====================================================
    # DISPLAY RESULT
    # =====================================================

    st.subheader("📊 Stress Prediction")

    if prediction == "High":

        st.error("🔴 Predicted Stress Level: HIGH")

        st.write(
            "Your current responses indicate a higher level of "
            "stress according to the trained machine learning model."
        )

    elif prediction == "Medium":

        st.warning("🟡 Predicted Stress Level: MEDIUM")

        st.write(
            "Your current responses indicate a moderate level of "
            "stress according to the trained machine learning model."
        )

    else:

        st.success("🟢 Predicted Stress Level: LOW")

        st.write(
            "Your current responses indicate a lower level of "
            "stress according to the trained machine learning model."
        )

    st.info(
        "This prediction is based on the patterns learned from "
        "the StressSense dataset."
    )
