import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Health Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

# Location of streamlit_app.py
BASE_DIR = Path(__file__).resolve().parent

# Model location
MODEL_PATH = (
    BASE_DIR
    / "artifacts"
    / "models"
    / "health_insurance_cost_regression_model.joblib"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


model = load_model()


# ============================================================
# TITLE
# ============================================================

st.title("🏥 Health Insurance Cost Prediction")

st.write(
    "Upload a CSV file containing customer health insurance "
    "details to predict the annual insurance cost."
)


# ============================================================
# MODEL CHECK
# ============================================================

if model is None:

    st.error("❌ Model file not found.")

    st.write("Streamlit is looking for the model here:")

    st.code(str(MODEL_PATH))

    st.info(
        "Make sure the model exists inside "
        "artifacts/models/health_insurance_cost_regression_model.joblib"
    )

    # Diagnostic information
    with st.expander("🔍 Docker / File Diagnostic"):

        st.write("Application directory:")
        st.code(str(BASE_DIR))

        st.write("Model path:")
        st.code(str(MODEL_PATH))

        st.write("Model exists:")
        st.write(MODEL_PATH.exists())

        artifacts_dir = BASE_DIR / "artifacts"

        st.write("Artifacts directory exists:")
        st.write(artifacts_dir.exists())

        if artifacts_dir.exists():
            st.write("Files inside artifacts:")

            for file in artifacts_dir.rglob("*"):
                if file.is_file():
                    st.code(str(file))

    st.stop()


# ============================================================
# MODEL LOADED SUCCESSFULLY
# ============================================================

st.success("✅ Model loaded successfully!")


# ============================================================
# CSV UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        # Read CSV
        data = pd.read_csv(uploaded_file)

        st.subheader("📊 Uploaded Data")

        st.dataframe(
            data,
            use_container_width=True
        )

        st.write(
            f"Rows: **{data.shape[0]}** | "
            f"Columns: **{data.shape[1]}**"
        )


        # ====================================================
        # PREDICTION
        # ====================================================

        if st.button("🔮 Predict Insurance Cost"):

            try:

                # Make a copy so original uploaded data is unchanged
                input_data = data.copy()

                # If the CSV contains the target column,
                # remove it before prediction.
                possible_target_columns = [
                    "charges",
                    "insurance_cost",
                    "insurance_charge",
                    "annual_insurance_cost",
                    "target"
                ]

                for column in possible_target_columns:
                    if column in input_data.columns:
                        input_data = input_data.drop(
                            columns=[column]
                        )

                # Make predictions
                predictions = model.predict(input_data)

                # Add predictions to output
                result = data.copy()

                result["Predicted_Insurance_Cost"] = predictions

                # Display results
                st.subheader("💰 Prediction Results")

                st.dataframe(
                    result,
                    use_container_width=True
                )


                # =================================================
                # DOWNLOAD RESULTS
                # =================================================

                csv_data = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=csv_data,
                    file_name="insurance_predictions.csv",
                    mime="text/csv"
                )


            except Exception as e:

                st.error(
                    "❌ Prediction failed."
                )

                st.exception(e)


    except Exception as e:

        st.error(
            f"❌ Could not read the CSV file: {e}"
        )