import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Create Dummy Data (Since you're starting from scratch)
data = {
    'Income': [5000, 2000, 8000, 1000, 4500, 3200, 7000, 1500],
    'Credit_Score': [750, 580, 800, 300, 720, 640, 780, 400],
    'Loan_Amount': [200, 100, 400, 50, 150, 120, 300, 80],
    'Approved': [1, 0, 1, 0, 1, 0, 1, 0] # 1 = Yes, 0 = No
}
df = pd.DataFrame(data)

# 2. Split into Features (X) and Target (y)
X = df.drop('Approved', axis=1)
y = df['Approved']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Train the Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 5. Predict for a new person (Income=6000, Credit=700, Loan=200)
new_customer = [[6000, 700, 200]]
prediction = model.predict(new_customer)

print(f"Loan Approved? {'Yes' if prediction[0] == 1 else 'No'}")