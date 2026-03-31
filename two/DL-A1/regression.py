import numpy as np

def add_intercept(X):
    """
    Add a column of 1s to X for theta_0
    """
    m = X.shape[0]
    ones = np.ones((m, 1))
    return np.hstack((ones, X))


def compute_cost(X, y, theta):
    """
    Mean Squared Error cost function
    J(theta) = (1 / 2m) * sum((h(x) - y)^2)
    """
    m = len(y)

    predictions = X @ theta          # (m, n) @ (n,) → (m,)
    errors = predictions - y

    cost = (1 / (2 * m)) * np.sum(errors ** 2)
    return cost


def gradient_descent(X, y, theta, alpha, iterations):
    """
    Performs gradient descent to learn theta
    """
    m = len(y)
    cost_history = []

    for i in range(iterations):
        predictions = X @ theta
        errors = predictions - y

        gradients = (1 / m) * (X.T @ errors)
        theta = theta - alpha * gradients

        cost = compute_cost(X, y, theta)
        cost_history.append(cost)

    return theta, cost_history


def predict(X, theta):
    """
    Predict output using learned theta
    """
    return X @ theta


# ======================
# Feature Scaling
# ======================
def feature_scale(X):
    """
    Standardize features: (X - mean) / std
    Returns scaled X, mean, std
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    X_scaled = (X - mean) / std
    return X_scaled, mean, std


def apply_feature_scale(X, mean, std):
    """
    Apply scaling using existing mean and std (for predictions)
    """
    return (X - mean) / std


def generate_polynomial_features(X, degree=2):
    """
    Generate polynomial features up to given degree (only powers, no cross terms)
    Example:
    X = [x1, x2] → [x1, x2, x1^2, x2^2]
    """
    X_poly = X.copy()

    for d in range(2, degree + 1):
        X_poly = np.hstack((X_poly, X ** d))

    return X_poly