import streamlit as st
import hashlib
import joblib
import pandas as pd

# ==========================================
# 🔐 PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Student Performance Dashboard", layout="centered")

# ==========================================
# 🔐 AUTHENTICATION
# ==========================================

users = {
    "admin": hashlib.sha256("admin123".encode()).hexdigest(),
    "teacher": hashlib.sha256("teacher123".encode()).hexdigest()
}

def check_password(username, password):
    if username in users:
        return users[username] == hashlib.sha256(password.encode()).hexdigest()
    return False

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("🔐 Login Required")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if check_password(username, password):
            st.session_state.logged_in = True
            st.success("Login Successful ✅")
            st.rerun()
        else:
            st.error("Invalid Username or Password")

    st.stop()

# ==========================================
# 🎨 FIXED UI STYLE (TEXT VISIBILITY FIXED)
# ==========================================

st.markdown(
    """
    <style>
    /* Background */
    .stApp {
        background: linear-gradient(to right, #e3f2fd, #ffffff);
        color: #000000;
    }

    /* Force all text to dark */
    html, body, [class*="css"] {
        color: #000000 !important;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #0d47a1 !important;
        font-weight: 700;
    }

    /* Input labels */
    label {
        color: #000000 !important;
        font-weight: 600;
    }

    /* Buttons */
    .stButton>button {
        background-color: #1565c0;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 100%;
        font-weight: 600;
    }

    .stButton>button:hover {
        background-color: #0d47a1;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# LOGOUT BUTTON
# ==========================================

if st.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

# ==========================================
# LOAD SAVED MODELS
# ==========================================

clf = joblib.load("classifier_model.pkl")
reg = joblib.load("regressor_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# ==========================================
# DASHBOARD UI
# ==========================================

st.title("🎓 Student Performance Prediction System")
st.markdown("Enter student details below:")

exam_score = st.number_input("Exam Score", 0.0, 100.0)
assignment_score = st.number_input("Assignment Score", 0.0, 100.0)
quiz_score = st.number_input("Quiz Score", 0.0, 100.0)
study_hours = st.number_input("Study Hours per Day", 0.0, 24.0)
attendance = st.number_input("Attendance (%)", 0.0, 100.0)

input_dict = {
    "Exam_Score": exam_score,
    "Assignment_Score": assignment_score,
    "Quiz_Score": quiz_score,
    "Study_Hours": study_hours,
    "Attendance": attendance
}

input_df = pd.DataFrame([input_dict])
input_df = pd.get_dummies(input_df, drop_first=True)

for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[feature_columns]

# ==========================================
# PREDICTION SECTION
# ==========================================

if st.button("Predict Performance"):

    input_scaled = scaler.transform(input_df)

    class_pred = clf.predict(input_scaled)[0]
    reg_pred = reg.predict(input_scaled)[0]

    st.subheader("📊 Prediction Results")

    st.write("### 🎯 Predicted Average Score:")
    st.success(round(reg_pred, 2))

    st.write("### 🏆 Performance Level:")
    st.info(class_pred)

    # ==========================================
    # 🔥 ADVANCED RECOMMENDATION SYSTEM
    # ==========================================

    st.write("### 📚 Personalized Recommendation:")

    recommendations = []

    if exam_score < 40:
        recommendations.append("🔴 Exam score is critically low. Revise core fundamentals immediately.")
        recommendations.append("📘 Practice at least 2 previous year question papers per week.")
    elif exam_score < 60:
        recommendations.append("🟡 Exam performance is moderate. Improve answer structure and time management.")
        recommendations.append("✍ Focus on writing complete structured answers with proper headings.")
    else:
        recommendations.append("🟢 Strong exam performance. Start solving higher difficulty problems.")
        recommendations.append("🚀 Consider mentoring peers to strengthen your own concepts.")

    if assignment_score < 50:
        recommendations.append("📂 Improve assignment research depth and presentation quality.")
        recommendations.append("⏰ Avoid last-minute submissions. Plan assignments early.")
    else:
        recommendations.append("✅ Assignment consistency is good. Maintain documentation quality.")

    if quiz_score < 50:
        recommendations.append("⚡ Quiz scores indicate weak quick-recall ability.")
        recommendations.append("🧠 Revise daily for 20 minutes to improve retention.")
    else:
        recommendations.append("✅ Quiz performance shows good concept clarity.")

    if study_hours < 2:
        recommendations.append("⏳ Study time is too low. Target minimum 2–3 focused hours daily.")
        recommendations.append("📅 Create a fixed daily timetable.")
    elif study_hours > 6:
        recommendations.append("⚠ Excessive study hours may cause burnout.")
        recommendations.append("🧘 Include breaks and physical activity.")
    else:
        recommendations.append("👍 Study hours are balanced and effective.")

    if attendance < 75:
        recommendations.append("📌 Attendance is below academic requirement.")
        recommendations.append("🎓 Regular classes improve conceptual clarity.")
    elif attendance > 90:
        recommendations.append("🌟 Excellent attendance! Strong discipline observed.")
    else:
        recommendations.append("✅ Attendance is acceptable. Try to maintain above 85%.")

    if reg_pred < 50:
        recommendations.append("🚨 Overall academic risk detected.")
        recommendations.append("📋 Immediate action plan: Daily revision + Weekly mock tests.")
        recommendations.append("👨‍🏫 Consider faculty guidance or peer study groups.")
    elif reg_pred < 75:
        recommendations.append("📊 Performance is average but improvable.")
        recommendations.append("📈 Focus on consistency rather than last-minute preparation.")
        recommendations.append("📝 Attempt monthly self-assessment tests.")
    else:
        recommendations.append("🏆 Excellent overall academic standing.")
        recommendations.append("🎯 Set higher academic goals like distinction or rank.")
        recommendations.append("📚 Explore advanced certifications or competitive exams.")

    recommendations.append("💡 Small daily improvements create big semester results.")
    recommendations.append("🔥 Consistency beats motivation. Stay disciplined.")

    for rec in recommendations:
        st.write(rec)

    # ==========================================
    # 📈 PERFORMANCE TREND GRAPH
    # ==========================================

    st.subheader("📈 Performance Trend")

    performance_data = pd.DataFrame(
        {
            "Score": [exam_score, assignment_score, quiz_score, attendance]
        },
        index=["Exam", "Assignment", "Quiz", "Attendance"]
    )

    st.line_chart(performance_data)