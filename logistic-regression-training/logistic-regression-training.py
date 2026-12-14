import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    x = np.asarray(X,dtype=float)
    y = np.asarray(y,dtype=float)
    m,n = x.shape
    # Initialize weights and bias
    w = np.zeros(n)
    b = 0.0 
    # Gradient descent
    for _ in range(steps):
        # Forward propagation
        z = np.dot(x,w) + b
        y_pred = _sigmoid(z)
        # Calculate gradients
        e = y_pred - y
        dw = np.dot(x.T,e) / m
        db = np.sum(e) / m
        # Update parameters
        w -= lr * dw
        b -= lr * db
    return w, float(b)    