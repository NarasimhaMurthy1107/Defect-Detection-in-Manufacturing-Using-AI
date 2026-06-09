import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib

# Load dataset
df = pd.read_csv("dataset/train.csv")

# Defect classes
target_cols = [
    'Pastry',
    'Z_Scratch',
    'K_Scatch',
    'Stains',
    'Dirtiness',
    'Bumps',
    'Other_Faults'
]

# Create target label
df['Defect_Type'] = df[target_cols].idxmax(axis=1)

# Features and target
X = df.drop(columns=target_cols + ['Defect_Type', 'id'])
y = df['Defect_Type']

# Convert text labels to numbers
label_map = {label: idx for idx, label in enumerate(y.unique())}
y = y.map(label_map)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# XGBoost model
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='multi:softmax',
    eval_metric='mlogloss'
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("=" * 40)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("=" * 40)

# Save model
joblib.dump(model, "defect_detection_model.pkl")

print("Model saved as defect_detection_model.pkl")