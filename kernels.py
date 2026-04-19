"""
kernels.py — Four kernel functions for SVM.

Each kernel computes K(X, Y): a pairwise similarity matrix.
The kernel trick: instead of explicitly mapping data to a high-dimensional
feature space phi(x), we compute K(x,y) = <phi(x), phi(y)> directly.
"""

import numpy as np


def linear_kernel(X, Y):
    """
    K(x, y) = x^T y
    Implicit feature map: identity (no transformation).
    Best for: high-dimensional sparse data (e.g. text).
    Prediction can collapse to O(d) by precomputing w = sum alpha_i y_i x_i.
    """
    return X @ Y.T


def polynomial_kernel(X, Y, degree=3, coef0=1.0):
    """
    K(x, y) = (x^T y + coef0)^degree
    Implicit feature space: all monomials up to `degree` — C(d+p, p) dimensions.
    Key insight: degree is essentially FREE at kernel computation time.
    The implicit space explodes but the kernel cost stays O(n^2 d).
    """
    return (X @ Y.T + coef0) ** degree


def rbf_kernel(X, Y, gamma=1.0):
    """
    K(x, y) = exp(-gamma * ||x - y||^2)
    Implicit feature space: INFINITE dimensional (via Taylor expansion of exp).
    gamma controls locality:
      large gamma -> narrow Gaussian -> complex wiggly boundary (overfit risk)
      small gamma -> wide Gaussian  -> smooth boundary (underfit risk)

    Efficient computation via:
      ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x^T y
    Avoids an explicit O(n^2 d) loop.
    """
    X_norm = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y ** 2, axis=1).reshape(1, -1)
    dist_sq = X_norm + Y_norm - 2 * (X @ Y.T)
    dist_sq = np.maximum(dist_sq, 0)  # clamp floating point negatives
    return np.exp(-gamma * dist_sq)


def sigmoid_kernel(X, Y, gamma=0.01, coef0=0.0):
    """
    K(x, y) = tanh(gamma * x^T y + coef0)
    Mimics a neural network with one hidden layer (tanh activation).
    WARNING: Not always a valid Mercer kernel — can be non-PSD for some params.
    """
    return np.tanh(gamma * (X @ Y.T) + coef0)


KERNELS = {
    "linear":  linear_kernel,
    "poly":    polynomial_kernel,
    "rbf":     rbf_kernel,
    "sigmoid": sigmoid_kernel,
}
