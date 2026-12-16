import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y = np.asarray(y)

    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    prob = counts/len(y)
    entropy = - np.sum(prob * np.log2(prob))
    return float(entropy)