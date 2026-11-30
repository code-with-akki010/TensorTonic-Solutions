import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    # Write code here
    data = np.asarray(x, dtype = float)
    rng = np.random.default_rng(seed)
    n = len(data)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(data , size = n,replace=True)
        bootstrap_means.append(np.mean(sample))
    bootstrap_means = np.asarray(bootstrap_means, dtype=float)
    alpha = 1 - ci
    lower = np.percentile(bootstrap_means, (alpha / 2)*100)
    upper = np.percentile(bootstrap_means, (1 - alpha / 2)*100)
    return {
        "bootstrap_mean": float(np.mean(bootstrap_means)),
        "lower": float(lower),
        "upper": float(upper)
    }