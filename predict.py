import numpy as np
import joblib
import pandas as pd

# 1. Load the model from the proper folder
model = joblib.load('models/disease_model.pkl')

# 2. Make it Interactive: Ask the user for data
print("--- Disease Risk Assessment Tool ---")
age = float(input("Enter Patient Age: "))
bmi = float(input("Enter BMI: "))
bp = float(input("Enter Blood Pressure: "))
glucose = float(input("Enter Glucose Level: "))

# 3. Create a DataFrame with the CORRECT names
# This is what stops the "Feature Names" warning!
sample = pd.DataFrame([[age, bmi, bp, glucose]], 
                      columns=['age', 'bmi', 'blood_pressure', 'glucose'])

# 4. Predict
prediction = model.predict(sample)

# 5. Human-readable result
result = "⚠️ HIGH RISK" if prediction[0] == 1 else "✅ LOW RISK"
print(f"\nAnalysis Result: {result}")
