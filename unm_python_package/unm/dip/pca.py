# pca.py (unm.dip)

import numpy as np

def whiten(X : np.ndarray, centered=True):
    Xc = X.copy()
    if not centered:
        Xc = Xc - Xc.mean()

    # Eigen-decompose covariance
    V, Σ, Vt = np.linalg.svd(Xc, full_matrices=False)
    
    # Eigenvalues of covariance
    Lambda = (Σ**2) / (Xc.shape[0] - 1)

    
    eps = 1e-5              # regularize in case some eigenvalues ≈0
    
    # Rotate and scale X
    W = Vt.T @ np.diag(1 / np.sqrt(Lambda + eps))    # whiting matrix
 
    X_white = X @ W         # directions are now uncorrelated

    return X_white
    # Rotate back
    # return X_white @ V     # keep data aligned with original axis

