import pandas as pd
import joblib

# Load model
model = joblib.load("defect_detection_model.pkl")

# Load test data
test_df = pd.read_csv("dataset/test.csv")

# Remove id column
X_test = test_df.drop(columns=["id"])

# Predict
predictions = model.predict(X_test)

# Save report
report = pd.DataFrame({
    "ID": test_df["id"],
    "Predicted_Defect_Class": predictions
})

report.to_csv("defect_report.csv", index=False)

print("Defect report generated successfully!")
