import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib 

#load data
data = pd.read_csv('student_performance.csv')
data = data.dropna()

X = data[['weekly_self_study_hours', 'attendance_percentage', 'class_participation']]
y = data['grade']

#split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(solver='saga', multi_class='multinomial', max_iter=500)
model.fit(X_train_scaled, y_train)

#evaluate
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))

#save model and scaler
joblib.dump(model, 'student_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved!")
