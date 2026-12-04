import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    # Write code here
    w = np.array(param, dtype=float)
    g = np.array(grad, dtype=float)
    m = np.array(m, dtype=float)
    v = np.array(v, dtype=float)
    # Update First Moment
    m_new = beta1 * m + (1 - beta1) * g
    # Update Second Moment
    v_new = beta2 * v + (1 - beta2) * (g**2)
    # Bias Correction
    m_hat = m_new / (1 - beta1 ** t)
    v_hat = v_new / (1 - beta2 ** t)
    # Parameter Update
    param_new = w - ((lr * m_hat) / ((np.sqrt(v_hat)) + eps))
    return param_new,m_new,v_new
                     