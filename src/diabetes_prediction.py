# diabetes_prediction.py

# ------------------------------------------
# Step 1: Import Libraries
# ------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ------------------------------------------
# Step 2: Load Dataset
# ------------------------------------------
print("Loading dataset...")
df = pd.read_csv('diabetes.csv')
print("✅ Dataset loaded successfully!")

# Display first few rows
print("\nFirst 5 rows of the dataset:\n", df.head())

# ------------------------------------------
# Step 3: Check Information and Summary
# ------------------------------------------
print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:\n", df.describe())

# ------------------------------------------
# Step 4: Handle Missing Values (replace 0s)
# ------------------------------------------
# Step 4: Handle Missing Values (replace 0s)
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols] = df[cols].replace(0, np.nan)
df.fillna(df.mean(), inplace=True)
print("\n✅ Missing values handled successfully!")


# ------------------------------------------
# Step 5: Split Dataset into Features & Target
# ------------------------------------------
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\n✅ Dataset split into training and testing sets!")

# ------------------------------------------
# Step 6: Train Models
# ------------------------------------------
print("\nTraining models...")

lr = LogisticRegression(max_iter=1000)
svm = SVC(kernel='linear')
rf = RandomForestClassifier(random_state=42)

lr.fit(X_train, y_train)
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("✅ All models trained successfully!")

# ------------------------------------------
# Step 7: Evaluate Models
# ------------------------------------------
print("\nModel Evaluation Results:\n")

models = {
    'Logistic Regression': lr,
    'Support Vector Machine': svm,
    'Random Forest': rf
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc*100:.2f}%")

# ------------------------------------------
# Step 8: Show Confusion Matrix & Report for Best Model
# ------------------------------------------
best_model = rf  # Random Forest usually performs best
y_pred_best = best_model.predict(X_test)

print("\nConfusion Matrix (Random Forest):\n", confusion_matrix(y_test, y_pred_best))
print("\nClassification Report:\n", classification_report(y_test, y_pred_best))

# ------------------------------------------
# Step 9: Save Best Model
# ------------------------------------------
joblib.dump(best_model, 'diabetes_model.pkl')
print("\n✅ Model saved as 'diabetes_model.pkl'")

# ------------------------------------------
# Step 10: Test with a Sample Input
# ------------------------------------------
sample_input = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])  # example patient data
prediction = best_model.predict(sample_input)

if prediction[0] == 1:
    print("\n🔍 Prediction: The person is likely Diabetic.")
else:
    print("\n🔍 Prediction: The person is likely NOT Diabetic.")

print("\n🎯 Program completed successfully!")
