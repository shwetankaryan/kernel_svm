"""
svm.py — KernelSVM classifier.

Primal:  min (1/2)||w||^2 + C * sum max(0, 1 - y_i(w^T phi(x_i) + b))
Dual:    max sum alpha_i - (1/2) sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)

Representer theorem: w = sum_i alpha_i y_i phi(x_i)
Prediction:         f(x) = sum_i alpha_i y_i K(x_i, x) + b
                          = dual_coef_ @ K(support_vectors_, x) + intercept_
"""

import numpy as np
import time

from kernels import KERNELS
from smo import SMOSolver


class KernelSVM:
    """
    Binary SVM with pluggable kernels trained via SMO.

    Parameters
    ----------
    kernel : str or callable
        'linear', 'poly', 'rbf', 'sigmoid'
    C : float
        Regularization. Large C = hard margin. Small C = soft margin.
    tol : float
        KKT tolerance.
    max_iter : int
        Max SMO passes.
    **kernel_params
        Forwarded to the kernel function (e.g. gamma=0.5, degree=3).
    """

    def __init__(self, kernel="rbf", C=1.0, tol=1e-3, max_iter=100, **kernel_params):
        self.kernel = kernel
        self.C = C
        self.tol = tol
        self.max_iter = max_iter
        self.kernel_params = kernel_params

        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.dual_coef_ = None
        self.intercept_ = None
        self.n_support_ = None
        self.fit_time_ = None
        self._kernel_fn = None

    def _resolve_kernel(self):
        if callable(self.kernel):
            return lambda X, Y: self.kernel(X, Y, **self.kernel_params)
        if self.kernel not in KERNELS:
            raise ValueError(f"Unknown kernel '{self.kernel}'. Choose from {list(KERNELS.keys())}")
        fn = KERNELS[self.kernel]
        return (lambda X, Y: fn(X, Y, **self.kernel_params)) if self.kernel_params else fn

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if not set(np.unique(y)).issubset({-1.0, 1.0}):
            raise ValueError("Labels must be -1 or +1")

        self._kernel_fn = self._resolve_kernel()

        t0 = time.perf_counter()
        solver = SMOSolver(C=self.C, tol=self.tol, max_iter=self.max_iter,
                           kernel_fn=self._kernel_fn)
        alphas, b, sv_mask = solver.fit(X, y)
        self.fit_time_ = time.perf_counter() - t0

        self.support_vectors_ = X[sv_mask]
        self.support_vector_labels_ = y[sv_mask]
        self.dual_coef_ = alphas[sv_mask] * y[sv_mask]
        self.n_support_ = int(sv_mask.sum())

        # Recompute bias from unbound SVs for numerical stability
        K_sv = self._kernel_fn(self.support_vectors_, self.support_vectors_)
        margins = self.dual_coef_ @ K_sv
        unbound = (alphas[sv_mask] > 1e-8) & (alphas[sv_mask] < self.C - 1e-8)
        if unbound.any():
            self.intercept_ = float(np.mean(
                self.support_vector_labels_[unbound] - margins[unbound]
            ))
        else:
            self.intercept_ = float(np.mean(self.support_vector_labels_ - margins))

        return self

    def decision_function(self, X):
        """Signed distance to decision boundary. f(x) = dual_coef @ K(sv, x) + b"""
        if self.support_vectors_ is None:
            raise RuntimeError("Call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        K = self._kernel_fn(self.support_vectors_, X)
        return self.dual_coef_ @ K + self.intercept_

    def predict(self, X):
        return np.sign(self.decision_function(X))

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))

    def __repr__(self):
        return (f"KernelSVM(kernel={self.kernel!r}, C={self.C}, "
                f"n_support={self.n_support_}, fit_time={self.fit_time_:.3f}s)")
