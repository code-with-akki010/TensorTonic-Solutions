import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    # Write code here
    p = np.array(p,dtype=float)
    q = np.array(q,dtype=float)
    q = np.clip(q, eps, None)
    mask = p > 0
    d_kl = np.sum(p[mask]*(np.log(p[mask]/q[mask])))
    return float(d_kl)