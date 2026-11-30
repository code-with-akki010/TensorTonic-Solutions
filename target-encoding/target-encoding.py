import pandas as pd
import numpy as np
def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    # Write code here
    x = np.asarray(categories)
    y = np.asarray(targets, dtype=float)
    result = []
    for category in x:
        mask = x == category
        encoded_value = np.mean(y[mask])
        result.append(float(encoded_value))
    return result