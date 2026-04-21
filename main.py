import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# This checks and creates BOTH folders if they are missing
for folder in ['models', 'data']:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Reproducibility
np.random.seed(42)

# Create synthetic patient dataset
data = pd.DataFrame({
    'age': np.random.randint(20, 80, 100),
    'bmi': np.random.normal(25, 5, 100),
    'blood_pressure': np.random.normal(120, 15, 100),
    'glucose': np.random.normal(100, 30, 100),
})

# Define risk condition
data['risk'] = ((data['bmi'] > 28) | (data['glucose'] > 125)).astype(int)

# --- EDA ---
print(data.describe())
print("\nClass distribution:\n", data['risk'].value_counts())

# Features & target
X = data[['age', 'bmi', 'blood_pressure', 'glucose']]
y = data['risk']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("\nModel Accuracy:", accuracy)

# --- SAVE DATA (New Pro Step) ---
data.to_csv('data/patient_data.csv', index=False)
print("Dataset saved in data/patient_data.csv")

# Save model
joblib.dump(model, 'models/disease_model.pkl')
print("Model saved in models/disease_model.pkl")