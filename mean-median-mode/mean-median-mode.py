from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    mean = float(np.mean(x)) #mean
    median = float(np.median(x)) #median
    #mode
    freq = Counter(x)
    mode = float(max(freq, key = freq.get))
    return {
        "mean" : mean,
        "median" : median,
        "mode" : mode
    }