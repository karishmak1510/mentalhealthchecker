import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open("models/stress_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

print("\n🧠 Mental Health Stress Prediction System")

# Human inputs (SAME COUNT = 6)
age = int(input("Age: "))
sleep = float(input("Sleep hours: "))
work = float(input("Work hours: "))
anxiety = int(input("Anxiety (0-10): "))
depression = int(input("Depression (0-10): "))
support = int(input("Social support (0-10): "))

user_input = np.array([[age, sleep, work, anxiety, depression, support]])
user_input_scaled = scaler.transform(user_input)

prediction = model.predict(user_input_scaled)[0]

print("\n🔍 RESULT")
if prediction == 1:
    print("⚠️ Person is under STRESS")
else:
    print("✅ Person is NOT under stress")
