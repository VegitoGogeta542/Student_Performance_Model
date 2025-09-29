import numpy as np
import joblib
import pandas as pd

model = joblib.load('student_model.pkl')
scaler = joblib.load('scaler.pkl')

weekly_hours = float(input("Weekly self-study hours: "))
attendance = float(input("Attendance percentage: "))
participation = float(input("Class participation score: "))

X_new = pd.DataFrame([{
    'weekly_self_study_hours': weekly_hours,
    'attendance_percentage': attendance,
    'class_participation': participation
}])
X_new_scaled = scaler.transform(X_new)

# Predict
prediction = model.predict(X_new_scaled)
print("🎓 Predicted Grade:", prediction[0])