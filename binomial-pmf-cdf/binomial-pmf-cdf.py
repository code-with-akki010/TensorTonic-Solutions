import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here
    if k < 0:
        return {"pmf": 0.0, "cdf": 0.0}

    if k > n:
        return {"pmf": 0.0, "cdf": 1.0}
        
    pmf = math.comb(n,k)*(p**k)*((1-p)**(n-k))
    cdf = 0.0 
    for i in range(k+1):
        prob = (math.comb(n,i)*(p**i)*((1-p)**(n-i)))
        cdf += prob    
    return {
        "pmf" : float(pmf) ,
        "cdf" : float(cdf)
    }
    pass