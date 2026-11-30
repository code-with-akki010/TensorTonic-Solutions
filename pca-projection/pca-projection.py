import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    x = np.asarray(X, dtype = float)
    #mean centering
    mean = np.mean(x, axis=0)
    x_centered = x - mean
    #covariance matrix
    covariance = np.cov(x_centered, rowvar = False)
    #eigen values and eigen vectors
    eigen_values , eigen_vectors = np.linalg.eigh(covariance)
    #sort eigen vectors by descending eigen values
    idx = np.argsort(eigen_values)[::-1]
    eigen_vectors = eigen_vectors[:, idx]
    #select principle components
    component = eigen_vectors[:, :k]
    #project data
    project_data = x_centered @ component
    return project_data