import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    x = np.asarray(X, dtype=float)
    # Mean-center each column
    x_centered = x - np.mean(x, axis=0)
    # Calculate standard deviation
    std = np.sqrt(np.sum(x_centered ** 2,axis=0))
    denom = np.outer(std,std)
    # Calculate correlation matrix
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        corr = (x_centered.T @ x_centered) / denom
    return corr