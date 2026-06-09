import streamlit as st
import pandas as pd
import joblib
target_cols = [
    'Pastry',
    'Z_Scratch',
    'K_Scatch',
    'Stains',
    'Dirtiness',
    'Bumps',
    'Other_Faults'
]

# Load trained model
model = joblib.load("defect_detection_model.pkl")

# Defect labels
label_map = {
    0: "Pastry",
    1: "Z_Scratch",
    2: "K_Scatch",
    3: "Stains",
    4: "Dirtiness",
    5: "Bumps",
    6: "Other_Faults"
}

# Required feature columns
required_columns = [
    'X_Minimum',
    'X_Maximum',
    'Y_Minimum',
    'Y_Maximum',
    'Pixels_Areas',
    'X_Perimeter',
    'Y_Perimeter',
    'Sum_of_Luminosity',
    'Minimum_of_Luminosity',
    'Maximum_of_Luminosity',
    'Length_of_Conveyer',
    'TypeOfSteel_A300',
    'TypeOfSteel_A400',
    'Steel_Plate_Thickness',
    'Edges_Index',
    'Empty_Index',
    'Square_Index',
    'Outside_X_Index',
    'Edges_X_Index',
    'Edges_Y_Index',
    'Outside_Global_Index',
    'LogOfAreas',
    'Log_X_Index',
    'Log_Y_Index',
    'Orientation_Index',
    'Luminosity_Index',
    'SigmoidOfAreas'
]

# Target columns present in train.csv
target_cols = [
    'Pastry',
    'Z_Scratch',
    'K_Scatch',
    'Stains',
    'Dirtiness',
    'Bumps',
    'Other_Faults'
]

st.set_page_config(
    page_title="Defect Detection AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Defect Detection in Manufacturing Using AI")

st.write(
    "Upload a steel plate dataset CSV file to predict manufacturing defects."
)

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        # Remove target columns if train.csv is uploaded
        for col in target_cols:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Check for ID column
        if "id" not in df.columns:
            st.error(
                "Invalid CSV. 'id' column is missing."
            )
            st.stop()

        ids = df["id"]

        X = df.drop(columns=["id"])

        # Validate required features
        missing_cols = [
            col for col in required_columns
            if col not in X.columns
        ]

        if missing_cols:
            st.error(
                "Invalid CSV format. Please upload a valid Steel Plate Defect dataset."
            )

            st.write("Missing Columns:")
            st.write(missing_cols)

            st.stop()

        # Prediction
        predictions = model.predict(X)

        predicted_labels = [
            label_map[p]
            for p in predictions
        ]

        results = pd.DataFrame({
            "ID": ids,
            "Predicted_Defect": predicted_labels
        })

        st.success("Prediction completed successfully!")

        st.subheader("Prediction Results")

        st.dataframe(results)

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Predictions",
            data=csv,
            file_name="defect_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")