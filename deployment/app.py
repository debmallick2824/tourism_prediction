import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="debmallick2824/machine_failure_model", filename="best_machine_failure_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Tourism Package Prediction App
st.title("Tourism Package Prediction App")
st.write("""
The primary objective is to build a model that predicts whether a customer will purchase the newly introduced Wellness Tourism Package before contacting them!
""")

# ----------------------------------------------------------
#  Page Setup
# ----------------------------------------------------------
st.set_page_config(page_title="Tourism Package Purchase Predictor", page_icon="🏝️", layout="wide")
#st.title(" Visit With Us – Wellness Tourism Package Purchase Prediction")
#st.write(
   # "Use this app to predict whether a customer is **likely to purchase** "
   # "the new Wellness Tourism Package. Enter details below "
#)

# ----------------------------------------------------------
# Sidebar Input Form
# ----------------------------------------------------------
st.sidebar.header(" Customer Information")

def user_input():
    # --- Personal Info ---
    st.sidebar.subheader(" Personal Information")
    age = st.sidebar.slider("Age", 18, 70, 35)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    marital_status = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    occupation = st.sidebar.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    monthly_income = st.sidebar.number_input("Monthly Income (₹)", 10000, 200000, 50000)

    # --- Travel & Lifestyle ---
    st.sidebar.subheader(" Travel & Lifestyle")
    number_of_trips = st.sidebar.slider("Number of Trips per Year", 0, 20, 2)
    number_of_children_visiting = st.sidebar.slider("Number of Children Visiting", 0, 5, 1)
    own_car = st.sidebar.selectbox("Owns a Car?", ["Yes", "No"])
    passport = st.sidebar.selectbox("Has Passport?", ["Yes", "No"])
    preferred_property_star = st.sidebar.slider("Preferred Property Star", 1, 5, 3)
    city_tier = st.sidebar.selectbox("City Tier", [1, 2, 3])

    # --- Sales Interaction ---
    st.sidebar.subheader("Sales Interaction Details")
    typeof_contact = st.sidebar.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
    duration_of_pitch = st.sidebar.slider("Duration of Pitch (mins)", 0, 60, 20)
    number_of_followups = st.sidebar.slider("Number of Follow-ups", 0, 10, 3)
    pitch_satisfaction_score = st.sidebar.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.sidebar.selectbox("Product Pitched", ["Basic", "Deluxe", "Super Deluxe", "King", "Queen"])
    number_of_person_visiting = st.sidebar.slider("Number of People Visiting", 1, 6, 2)
    designation = st.sidebar.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

    # --- Collect Inputs into DataFrame ---
    data = {
        "Age": age,
        "Gender": gender,
        "MaritalStatus": marital_status,
        "Occupation": occupation,
        "MonthlyIncome": monthly_income,
        "NumberOfTrips": number_of_trips,
        "NumberOfChildrenVisiting": number_of_children_visiting,
        "OwnCar": own_car,
        "Passport": 1 if passport == "Yes" else 0,
        "PreferredPropertyStar": preferred_property_star,
        "CityTier": city_tier,
        "TypeofContact": typeof_contact,
        "DurationOfPitch": duration_of_pitch,
        "NumberOfFollowups": number_of_followups,
        "PitchSatisfactionScore": pitch_satisfaction_score,
        "ProductPitched": product_pitched,
        "NumberOfPersonVisiting": number_of_person_visiting,
        "Designation": designation,
    }

    return pd.DataFrame(data, index=[0])

input_df = user_input()




# ----------------------------------------------------------
#  Preprocessing (Label Encoding)
# ----------------------------------------------------------
def preprocess(df):
    df = df.copy()
    label_cols = ["Gender", "MaritalStatus", "Occupation", "OwnCar", "ProductPitched", "Designation", "TypeofContact"]
    for col in label_cols:
        df[col] = LabelEncoder().fit_transform(df[col])
    return df

processed_input = preprocess(input_df)

# ----------------------------------------------------------
# Prediction Section
# ----------------------------------------------------------
st.subheader(" Prediction Result")

if st.button("🔍 Predict Purchase Probability"):
    try:
        prediction = model.predict(processed_input)
        prediction_proba = model.predict_proba(processed_input)

        result = " Likely to Purchase" if prediction[0] == 1 else " Not Likely to Purchase"
        confidence = np.max(prediction_proba[0]) * 100 if hasattr(model, "predict_proba") else 0

        st.success(f"**Prediction:** {result}")
        st.metric(label="Confidence", value=f"{confidence:.2f}%")

    except Exception as e:
        st.error(" Model not trained or invalid input. Please train the model and retry.")
        st.exception(e)

# ----------------------------------------------------------
#  Display Input Summary
# ----------------------------------------------------------
with st.expander(" View Input Summary"):
    st.dataframe(input_df)

# ----------------------------------------------------------
#  Optional: Model Retraining (for MLOps)
# ----------------------------------------------------------
if st.button(" Retrain Model (Demo)"):
    st.info("Retraining model using sample data...")

    try:
        df = pd.read_csv("tourism_project/data/tourism.csv")
        X = df.drop(["ProdTaken", "CustomerID"], axis=1)
        y = df["ProdTaken"]

        # Encode features
        X_encoded = preprocess(X)

        model = RandomForestClassifier(random_state=42)
        model.fit(X_encoded, y)

        joblib.dump(model, "models/model.pkl")
        st.success(" Model retrained and saved to tourism_project/models/model.pkl")
    except Exception as e:
        st.error(" Could not retrain model. Ensure dataset path is correct.")
        st.exception(e)
