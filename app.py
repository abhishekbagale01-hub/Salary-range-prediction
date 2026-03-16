import streamlit as st
import pandas as pd
import joblib
import time
from streamlit_echarts import st_echarts

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💼",
    layout="wide"
)

# -----------------------------
# AI Style Theme
# -----------------------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#0f172a,#1e293b);
    color:white;
}

h1 {
    color:#38bdf8;
    text-align:center;
}

.stButton>button {
    background-color:#38bdf8;
    color:black;
    font-weight:bold;
    border-radius:10px;
    padding:10px 20px;
}

.stTextInput>div>div>input {
    background-color:#1e293b;
    color:white;
}

textarea {
    background-color:#1e293b !important;
    color:white !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("final_salary_prediction_model.pkl")


model = joblib.load("final_salary_prediction_model.pkl")

# Load dataset
df = pd.read_csv("Jobs_NYC_Postings.csv")

# Extract agency list
agencies = sorted(df["Agency"].dropna().unique())

job_categories = sorted(df["Job Category"].dropna().unique())

locations = sorted(df["Work Location"].dropna().unique())

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("💼 Salary Prediction System")

st.sidebar.markdown("""
Machine Learning Model  
**XGBoost + NLP**

This AI tool predicts **minimum and maximum salary ranges**
based on job attributes and job descriptions.
""")

st.sidebar.markdown("---")
st.sidebar.info("Enter job details to generate predictions.")

# -----------------------------
# Main Title
# -----------------------------
st.title("💼 Salary Range Prediction App")

st.write("Predict minimum and maximum salary based on job information.")

# -----------------------------
# Input Fields
# -----------------------------
agency = st.selectbox(
    "Agency",
    agencies,
    index=None,
    placeholder="Search or select an agency..."
)

job_category = st.selectbox(
    "Job Category",
    job_categories,
    index=None,
    placeholder="Search job category..."
)

work_location = st.selectbox(
    "Work Location",
    locations,
    index=None,
    placeholder="Search work location..."
)

career_level = st.selectbox(
    "Career Level",
    ["Entry-Level", "Mid-Level", "Senior", "Manager"]
)



job_description = st.text_area("Job Description")

# -----------------------------
# Create Input Data
# -----------------------------
input_data = pd.DataFrame({
    "agency": [agency],
    "job_category": [job_category],
    "career_level": [career_level],
    "work_location": [work_location],
    "cleaned_description": [job_description],
    "full-time/part-time_indicator": ["Full-Time"]
})

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Salary Range", key="predict_button"):

    with st.spinner("AI is analyzing job data..."):
        time.sleep(2)

    prediction = model.predict(input_data)

    min_salary = prediction[0][0]
    max_salary = prediction[0][1]

    st.success("Prediction Complete")

    # -----------------------------
    # Salary Cards
    # -----------------------------
    col1, col2 = st.columns(2)

    col1.metric("Minimum Salary", f"₹{int(min_salary)}")
    col2.metric("Maximum Salary", f"₹{int(max_salary)}")

    # -----------------------------
    # Salary Chart
    # -----------------------------
    salary_df = pd.DataFrame({
        "Salary Type": ["Minimum Salary", "Maximum Salary"],
        "Salary": [min_salary, max_salary]
    })

    st.subheader("Salary Range Visualization")
    st.bar_chart(salary_df.set_index("Salary Type"))

    # -----------------------------
    # Salary Gauge Meter
    # -----------------------------
    avg_salary = (min_salary + max_salary) / 2

    option = {
        "series": [
            {
                "type": "gauge",
                "startAngle": 180,
                "endAngle": 0,
                "min": 0,
                "max": 200000,
                "progress": {"show": True},
                "detail": {"valueAnimation": True, "formatter": "₹{value}"},
                "data": [{"value": int(avg_salary), "name": "Predicted Salary"}],
            }
        ]
    }

    st.subheader("Predicted Salary Level")
    st_echarts(option, height="350px")
