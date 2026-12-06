import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    yi = np.array(y_true,dtype=float)
    si = np.array(y_score,dtype=float)
    li = np.maximum(0, margin - yi * si)
    if reduction == "mean" :
        return float(np.mean(li))
    elif reduction == "sum":
        return float(np.sum(li))
    elif reduction == "None":
        return li.tolist()
    else:
        raise ValueError("Invalid reduction")