
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("employee_attrition_model.pkl")

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👨‍💼",
    layout="wide"
)

st.title("👨‍💼 Employee Attrition Prediction System")
st.write("Predict whether an employee is likely to leave the company.")

st.sidebar.header("Employee Information")

with st.form("employee_form"):

    st.subheader("Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        Age = st.number_input("Age", 18, 60, 30)
        Gender = st.selectbox("Gender", ["Male", "Female"])
        MaritalStatus = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced"]
        )

    with col2:
        Education = st.selectbox(
            "Education Level", [1, 2, 3, 4, 5], index=2
        )
        EducationField = st.selectbox(
            "Education Field",
            ["Life Sciences", "Medical", "Marketing",
             "Technical Degree", "Other", "Human Resources"]
        )
        DistanceFromHome = st.number_input(
            "Distance From Home", 1, 29, 7
        )

    with col3:
        BusinessTravel = st.selectbox(
            "Business Travel",
            ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
        )
        Department = st.selectbox(
            "Department",
            ["Sales", "Research & Development", "Human Resources"]
        )
        JobRole = st.selectbox(
            "Job Role",
            ["Sales Executive", "Research Scientist",
             "Laboratory Technician", "Manufacturing Director",
             "Healthcare Representative", "Manager",
             "Sales Representative", "Research Director",
             "Human Resources"]
        )

    st.divider()
    st.subheader("Job and Salary Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        JobLevel = st.number_input("Job Level", 1, 5, 2)
        MonthlyIncome = st.number_input(
            "Monthly Income", 1009, 19999, 5000
        )
        DailyRate = st.number_input("Daily Rate", 102, 1499, 802)
        HourlyRate = st.number_input("Hourly Rate", 30, 100, 66)

    with col2:
        MonthlyRate = st.number_input(
            "Monthly Rate", 2094, 26999, 14235
        )
        PercentSalaryHike = st.number_input(
            "Percent Salary Hike", 11, 25, 14
        )
        StockOptionLevel = st.number_input(
            "Stock Option Level", 0, 3, 1
        )
        OverTime = st.selectbox("OverTime", ["No", "Yes"])

    with col3:
        NumCompaniesWorked = st.number_input(
            "Previous Companies Worked", 0, 9, 2
        )
        PerformanceRating = st.selectbox(
            "Performance Rating", [3, 4]
        )
        JobInvolvement = st.selectbox(
            "Job Involvement", [1, 2, 3, 4], index=2
        )

    st.divider()
    st.subheader("Satisfaction and Experience")

    col1, col2, col3 = st.columns(3)

    with col1:
        JobSatisfaction = st.selectbox(
            "Job Satisfaction", [1, 2, 3, 4], index=2
        )
        EnvironmentSatisfaction = st.selectbox(
            "Environment Satisfaction", [1, 2, 3, 4], index=2
        )
        RelationshipSatisfaction = st.selectbox(
            "Relationship Satisfaction", [1, 2, 3, 4], index=2
        )
        WorkLifeBalance = st.selectbox(
            "Work Life Balance", [1, 2, 3, 4], index=2
        )

    with col2:
        TotalWorkingYears = st.number_input(
            "Total Working Years", 0, 40, 10
        )
        YearsAtCompany = st.number_input(
            "Years At Company", 0, 40, 5
        )
        YearsInCurrentRole = st.number_input(
            "Years In Current Role", 0, 18, 3
        )
        YearsWithCurrManager = st.number_input(
            "Years With Current Manager", 0, 17, 3
        )

    with col3:
        YearsSinceLastPromotion = st.number_input(
            "Years Since Last Promotion", 0, 15, 1
        )
        TrainingTimesLastYear = st.number_input(
            "Training Times Last Year", 0, 6, 3
        )

    submit = st.form_submit_button(
        "Predict Employee Attrition",
        use_container_width=True
    )

if submit:

    input_data = pd.DataFrame([{
        "Age": Age,
        "BusinessTravel": BusinessTravel,
        "DailyRate": DailyRate,
        "Department": Department,
        "DistanceFromHome": DistanceFromHome,
        "Education": Education,
        "EducationField": EducationField,
        "EnvironmentSatisfaction": EnvironmentSatisfaction,
        "Gender": Gender,
        "HourlyRate": HourlyRate,
        "JobInvolvement": JobInvolvement,
        "JobLevel": JobLevel,
        "JobRole": JobRole,
        "JobSatisfaction": JobSatisfaction,
        "MaritalStatus": MaritalStatus,
        "MonthlyIncome": MonthlyIncome,
        "MonthlyRate": MonthlyRate,
        "NumCompaniesWorked": NumCompaniesWorked,
        "OverTime": OverTime,
        "PercentSalaryHike": PercentSalaryHike,
        "PerformanceRating": PerformanceRating,
        "RelationshipSatisfaction": RelationshipSatisfaction,
        "StockOptionLevel": StockOptionLevel,
        "TotalWorkingYears": TotalWorkingYears,
        "TrainingTimesLastYear": TrainingTimesLastYear,
        "WorkLifeBalance": WorkLifeBalance,
        "YearsAtCompany": YearsAtCompany,
        "YearsInCurrentRole": YearsInCurrentRole,
        "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "YearsWithCurrManager": YearsWithCurrManager
    }])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Employee Attrition: YES")
        st.write("The model predicts that the employee may leave the company.")
    else:
        st.success("Employee Attrition: NO")
        st.write("The model predicts that the employee may stay with the company.")

    probabilities = model.predict_proba(input_data)[0]
    class_probabilities = dict(zip(model.classes_, probabilities))

    st.write("Prediction Probability")

    st.metric(
        "Probability of Attrition",
        f"{class_probabilities[1] * 100:.2f}%"
    )

    st.metric(
        "Probability of Staying",
        f"{class_probabilities[0] * 100:.2f}%"
    )

    st.caption(
        "These are model estimates based on historical data, "
        "not certain predictions about an individual employee."
    )
