import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# 1. DATA
df = pd.DataFrame({
    'Tickets': [1, 2, 1, 4, 5, 7, 2, 6, 8, 9],
    'Churn':   [0, 0, 0, 0, 1, 1, 0, 1, 1, 1]
})
X = df[['Tickets']]
y = df['Churn']

# 2. TRAIN
model = LogisticRegression().fit(X, y)
boundary = -model.intercept_[0] / model.coef_[0][0]
print(f"Decision Boundary: {boundary:.2f} tickets")

# 3. PREDICT (Live User Input)
tickets_in = int(input("Enter tickets: "))
prob = model.predict_proba([[tickets_in]])[0][1] * 100

status = "RISK" if prob >= 50 else "LOW RISK"
print(f"Status: {status} | Churn Prob: {prob:.1f}%")

# 4. PLOT
x_vals = np.linspace(0, 10, 100).reshape(-1, 1)
y_vals = model.predict_proba(x_vals)[:, 1]

plt.plot(x_vals, y_vals, color='green', label='Model')
plt.scatter(df['Tickets'], df['Churn'], color='blue', label='Data')
plt.axvline(boundary, color='red', linestyle='--', label=f'Cutoff ({boundary:.2f})')

plt.title('Churn Classifier')
plt.legend()
plt.savefig('churn_plot.png')
