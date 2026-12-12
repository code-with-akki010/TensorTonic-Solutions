import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x = np.array(x,dtype=float)
    erf = np.vectorize(math.erf)(x / (math.sqrt(2)))
    gelu_x = 0.5 * x * (1 + erf)
    return gelu_x    