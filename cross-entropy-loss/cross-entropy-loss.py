import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    y_true = np.array(y_true,dtype=int)
    y_pred = np.array(y_pred,dtype=float)
    # Select probabilities of the correct classes
    correct_probs = y_pred[np.arange(len(y_true)), y_true]
    # Calculate mean cross-entropy loss
    loss = -np.mean(np.log(np.clip(correct_probs, 1e-15, 1.0)))
    return float(loss)