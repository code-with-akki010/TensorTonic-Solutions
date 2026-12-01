import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    # Write code here
    X = np.array(X, dtype=float)

    one_dim = X.ndim == 1

    if one_dim:
        X = X.reshape(-1, 1)

    for j in range(X.shape[1]):
        col = X[:, j]

        if np.all(np.isnan(col)):
            value = 0
        elif strategy == "mean":
            value = np.nanmean(col)
        elif strategy == "median":
            value = np.nanmedian(col)
        else:
            raise ValueError("Invalid strategy")

        X[np.isnan(col), j] = value

    return X.flatten() if one_dim else X