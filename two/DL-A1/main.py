import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from regression import (
    add_intercept,
    gradient_descent,
    predict,
    feature_scale,
    generate_polynomial_features
)

# ======================
# Load Dataset
# ======================
df = pd.read_csv("student.csv")

# ======================
# Univariable Regression
# ======================
X = df[['hours_studied']].values   # shape (m, 1)
y = df['exam_score'].values        # shape (m,)

X = add_intercept(X)               # shape (m, 2)
theta = np.zeros(X.shape[1])

alpha = 0.01
iterations = 1000

theta, cost_history = gradient_descent(X, y, theta, alpha, iterations)
print("Learned theta (Univariable):", theta)

preds = predict(X, theta)

# Plot regression line
plt.scatter(df['hours_studied'], y, label="Actual")
plt.plot(df['hours_studied'], preds, color='red', label="Prediction")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Univariable Linear Regression")
plt.legend()
plt.show()

# Cost convergence
plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Univariable Cost Convergence")
plt.show()


# ======================
# Multivariable Regression
# ======================
X_multi = df[['hours_studied', 'sleep_hours', 'attendance_percent', 'previous_scores']].values
y_multi = df['exam_score'].values

X_multi, mean, std = feature_scale(X_multi)
X_multi = add_intercept(X_multi)
theta_multi = np.zeros(X_multi.shape[1])

theta_multi, cost_history_multi = gradient_descent(X_multi, y_multi, theta_multi, alpha, iterations)
print("\nMultivariable Theta:", theta_multi)

preds_multi = predict(X_multi, theta_multi)

# Actual vs Predicted plot with reference line
plt.scatter(y_multi, preds_multi, label="Predicted")
plt.plot([y_multi.min(), y_multi.max()],
         [y_multi.min(), y_multi.max()],
         color='red', linestyle='--', label="Ideal")
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Multivariable Regression: Actual vs Predicted")
plt.legend()
plt.show()

# Cost convergence
plt.plot(cost_history_multi)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Multivariable Cost Convergence")
plt.show()


# ======================
# Polynomial Regression
# ======================
X_poly = df[['hours_studied', 'sleep_hours', 'attendance_percent', 'previous_scores']].values
y_poly = df['exam_score'].values

X_poly = generate_polynomial_features(X_poly, degree=2)
X_poly, mean_poly, std_poly = feature_scale(X_poly)
X_poly = add_intercept(X_poly)
theta_poly = np.zeros(X_poly.shape[1])

theta_poly, cost_history_poly = gradient_descent(X_poly, y_poly, theta_poly, alpha, iterations)
print("\nPolynomial Theta:", theta_poly)

preds_poly = predict(X_poly, theta_poly)

# Actual vs Predicted plot with reference line
plt.scatter(y_poly, preds_poly, label="Predicted")
plt.plot([y_poly.min(), y_poly.max()],
         [y_poly.min(), y_poly.max()],
         color='red', linestyle='--', label="Ideal")
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Polynomial Regression: Actual vs Predicted")
plt.legend()
plt.show()

# Cost convergence
plt.plot(cost_history_poly)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Polynomial Cost Convergence")
plt.show()


from sklearn.metrics import mean_squared_error, r2_score

# ======================
# Evaluate Models
# ======================

# Univariable
mse_uni = mean_squared_error(y, preds)
r2_uni = r2_score(y, preds)

# Multivariable
mse_multi = mean_squared_error(y_multi, preds_multi)
r2_multi = r2_score(y_multi, preds_multi)

# Polynomial
mse_poly = mean_squared_error(y_poly, preds_poly)
r2_poly = r2_score(y_poly, preds_poly)

# Log results
results = pd.DataFrame({
    "Model": ["Univariable", "Multivariable", "Polynomial"],
    "MSE": [mse_uni, mse_multi, mse_poly],
    "R2 Score": [r2_uni, r2_multi, r2_poly]
})

print("\nModel Comparison:\n", results)

# ======================
# Analytics / Insights
# ======================

best_model = results.sort_values("R2 Score", ascending=False).iloc[0]
print(f"\nBest Model: {best_model['Model']}")
print(f"MSE: {best_model['MSE']:.3f}, R2 Score: {best_model['R2 Score']:.3f}")