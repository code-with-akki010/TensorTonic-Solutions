import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    x = np.asarray(X, dtype=float)
    mean = np.mean(x, axis = 0)
    x_centered = x - mean
    result = np.dot(x_centered.T,x_centered) / (x.shape[0] - 1)
    return result