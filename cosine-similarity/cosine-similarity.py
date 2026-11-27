import numpy as np
import math 
def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code 
    sq_sum_x , sq_sum_y = 0,0
    for x , y in zip(a,b):
        sq_sum_x += x*x
        sq_sum_y += y*y
    sqrt_x = math.sqrt(sq_sum_x)
    sqrt_y = math.sqrt(sq_sum_y)
    if sqrt_x == 0 or sqrt_y == 0:
        return 0
    return (np.dot(a,b)) / (sqrt_x * sqrt_y)
    pass