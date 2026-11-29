import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    # Write code here
    pmf = np.array([1-p if value == 0 else p for value in x], dtype = np.float64)
    mean = float(p)
    variance = float(p*(1-p))
    return {
        "pmf" : pmf,
        "mean" : mean,
        "variance" : variance
    }
    pass