
import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# Load Saved Model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")


try:
    saved_data = load_model()

    preprocessor = saved_data["preprocessor"]
    model = saved_data["model"]
    model_name = saved_data["model_name"]
    test_rmse = saved_data["test_rmse"]
    test_mae = saved_data["test_mae"]
    feature_columns = saved_data["feature_columns"]

except FileNotFoundError:
    st.error(
        "Trained model file not found. "
        "Please check models/best_model.joblib."
    )
    st.stop()

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# -----------------------------
# Application Header
# -----------------------------
st.title("🎓 Student Exam Score Predictor")

st.write(
    "Enter the student's academic and personal information "
    "to predict their expected examination score."
)

st.divider()


# -----------------------------
# Student Input Form
# -----------------------------
st.subheader("Enter Student Information")

with st.form("student_input_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=20,
            step=1
        )

        gender = st.selectbox(
            "Gender",
            ["female", "male", "other"]
        )

        course = st.selectbox(
            "Course",
            ["b.com", "b.sc", "b.tech", "ba", "bba", "bca", "diploma"]
        )

        study_hours = st.number_input(
            "Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=4.0,
            step=0.5
        )

        class_attendance = st.number_input(
            "Class Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0
        )

        internet_access = st.selectbox(
            "Internet Access",
            ["yes", "no"]
        )

    with col2:

        sleep_hours = st.number_input(
            "Sleep Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )

        sleep_quality = st.selectbox(
            "Sleep Quality",
            ["average", "good", "poor"]
        )

        study_method = st.selectbox(
            "Study Method",
            [
                "coaching",
                "group study",
                "mixed",
                "online videos",
                "self-study"
            ]
        )

        facility_rating = st.selectbox(
            "Facility Rating",
            ["high", "low", "medium"]
        )

        exam_difficulty = st.selectbox(
            "Exam Difficulty",
            ["easy", "hard", "moderate"]
        )

    submitted = st.form_submit_button(
        "Predict Exam Score",
        use_container_width=True
    )


# -----------------------------
# Prediction
# -----------------------------
if submitted:

    student_data = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "course": course,
        "study_hours": study_hours,
        "class_attendance": class_attendance,
        "internet_access": internet_access,
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality,
        "study_method": study_method,
        "facility_rating": facility_rating,
        "exam_difficulty": exam_difficulty
    }])

    # Keep the same feature order used during training
    student_data = student_data[feature_columns]

    try:

        processed_data = preprocessor.transform(student_data)

        prediction = model.predict(processed_data)[0]

        # Approximate range based on held-out test RMSE
        lower_score = max(0, prediction - test_rmse)
        upper_score = min(100, prediction + test_rmse)

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                label="Predicted Exam Score",
                value=f"{prediction:.2f}"
            )

        with result_col2:

            st.metric(
                label="Test RMSE",
                value=f"{test_rmse:.2f}"
            )

        st.success(
            f"Estimated score range: "
            f"{lower_score:.2f} – {upper_score:.2f}"
        )

        st.caption(
            "This is an approximate guide calculated using the test RMSE. "
            "It is not a guaranteed confidence interval."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# -----------------------------
# Feature Importance
# -----------------------------
st.divider()
st.subheader("Understanding the Model")

st.write(
    "The chart below shows which input features the trained model "
    "relies on most when making predictions."
)

if hasattr(model, "feature_importances_"):

    try:

        feature_names = preprocessor.get_feature_names_out()

        importance_values = model.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance_df["Feature"] = (
            importance_df["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
        )

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=True
        )

        chart_data = importance_df.set_index("Feature")

        st.bar_chart(
            chart_data,
            horizontal=True
        )

        st.caption(
            "Feature importance describes the model's overall use of "
            "features. It does not prove that a feature causes a higher "
            "or lower exam score."
        )

    except Exception as error:

        st.warning(
            f"Feature importance chart could not be displayed: {error}"
        )

else:

    st.info("Feature importance is not available for this model.")


# -----------------------------
# Model Information
# -----------------------------
st.divider()
st.subheader("Model Information")

st.write(f"**Selected Model:** {model_name}")
st.write("**Evaluation Metrics:** RMSE and MAE")
st.write(f"**Test RMSE:** {test_rmse:.4f}")
st.write(f"**Test MAE:** {test_mae:.4f}")
st.write("**Prediction Type:** Regression")
st.write("**Model Status:** Loaded from saved trained model")

st.caption(
    "Student Score Prediction | Machine Learning and Deep Learning Project"
)
