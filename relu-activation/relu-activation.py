import numpy as np

def relu(x) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x = np.array(x, dtype = float)
    relu = np.maximum(0,x)
    return relu    