import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# CREATE DATASET

data = {
    'Income': [
        50000, 60000, 25000, 40000, 80000,
        30000, 90000, 35000, 75000, 45000,
        20000, 22000, 28000, 26000
    ],

    'Credit_Score': [
        700, 750, 400, 650, 800,
        500, 850, 480, 780, 620,
        350, 390, 450, 420
    ],

    'Loan_Amount': [
        10000, 15000, 12000, 13000, 20000,
        8000, 25000, 9000, 18000, 14000,
        30000, 28000, 25000, 27000
    ],

    'Approved': [
        1, 1, 0, 1, 1,
        0, 1, 0, 1, 1,
        0, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

# FEATURES AND LABELS


X = df[['Income', 'Credit_Score', 'Loan_Amount']]
y = df['Approved']

# SPLIT DATA


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# SCALE DATA

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# CREATE MODEL

model = LogisticRegression()

print("\nTraining model...\n")

model.fit(X_train, y_train)

# PREDICTIONS

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Predictions:")
print(predictions)

print("\nActual Values:")
print(y_test.values)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# CUSTOM USER TEST

print("\n===================================")
print("CUSTOM LOAN PREDICTION")
print("===================================\n")

income = float(input("Enter Income: "))
credit_score = float(input("Enter Credit Score: "))
loan_amount = float(input("Enter Loan Amount: "))

user_data = [[income, credit_score, loan_amount]]

# SCALE USER INPUT
user_data = scaler.transform(user_data)

result = model.predict(user_data)

if result[0] == 1:
    print("\nLoan Approved ✅")
else:
    print("\nLoan Rejected ❌")

print("\nProject Completed Successfully!")