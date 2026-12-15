import numpy as np
def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    p = np.asarray(points,dtype=float)
    c = np.asarray(centroids,dtype=float)
    distances = np.sum((p[:, np.newaxis, :] - c[np.newaxis, :, :])**2, axis=2)
    assignment = np.argmin(distances, axis=1)
    return assignment.tolist()