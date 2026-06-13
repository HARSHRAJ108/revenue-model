import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv('google_revenue_dataset (2).csv')


X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

from sklearn.ensemble import RandomForestRegressor

regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=0
)

regressor.fit(X, y)


year = int(input("Enter Year: "))
employees = float(input("Enter Employees: "))
rd = float(input("Enter R&D Expense (Billion): "))
capex = float(input("Enter Capital Expenditure (Billion): "))
op_income = float(input("Enter Operating Income (Billion): "))

# Predict revenue
prediction = regressor.predict(
    [[year, employees, rd, capex, op_income]]
)

print("\n--------------------------------")
print(f"Predicted Revenue: {prediction[0]:.2f} Billion USD")
print("--------------------------------")


y_pred = regressor.predict(X)


print("\nActual Revenue vs Predicted Revenue\n")

comparison = np.concatenate(
    (
        y_pred.reshape(len(y_pred), 1),
        y.reshape(len(y), 1)
    ),
    axis=1
)

print(comparison)


plt.scatter(y, y_pred, color='red')


plt.plot(
    [min(y), max(y)],
    [min(y), max(y)],
    color='blue'
)

plt.title('Actual vs Predicted Revenue')
plt.xlabel('Actual Revenue (Billion USD)')
plt.ylabel('Predicted Revenue (Billion USD)')

plt.show()