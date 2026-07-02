# Customer Churn Classifier

Lightweight binary classifier that uses **Logistic Regression** to predict customer churn based on the volume of support tickets raised. 

The script dynamically calculates the model's inflection point ($50\%$ churn probability) and outputs a visual chart mapping the training data against the sigmoid decision curve.

## Features
* **Dynamic Cutoff:** Automatically calculates the mathematical decision boundary line using model weights ($\text{Boundary} = -\frac{\beta_0}{\beta_1}$).
* **Auto-Visualization:** Automatically exports a high-resolution decision curve (`churn_plot.png`).

## Requirements

1. Python 3.10+
2. dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib
