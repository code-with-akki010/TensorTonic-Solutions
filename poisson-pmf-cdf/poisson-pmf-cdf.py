import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here
    if k < 0:
        return {
            "pmf" : 0.0,
            "cdf" : 0.0
        }
    pmf = (math.exp(-lam) * (lam ** k)) / (math.factorial(k))
    cdf = 0.0
    for i in range(k+1):
        prob = (math.exp(-lam) * (lam ** i)) / (math.factorial(i))
        cdf += prob 
    return {
        "pmf" : float(pmf),
        "cdf" : float(cdf)
    }