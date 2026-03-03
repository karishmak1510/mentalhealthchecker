import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pickle
import os

# Load cleaned data
df = pd.read_csv("data/processed/cleaned_data.csv")

# ✅ ONLY HUMAN-RELATED FEATURES (MANUALLY SELECTED)
feature_cols = df.columns[:6]   # example: first 6 meaningful columns
target_col = df.columns[-1]     # stress label

X = df[feature_cols]
y = df[target_col]

# Scaling (VERY IMPORTANT)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully ✅")
print("Accuracy:", accuracy)

# Save model + scaler
os.makedirs("models", exist_ok=True)
pickle.dump(model, open("models/stress_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("Model & scaler saved ✅")
