"""
tests/test_kernel_svm.py

Run with: pytest tests/ -v
"""

import numpy as np
import pytest
from kernel_svm import KernelSVM
from kernel_svm.kernels import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel


# ── Kernel properties ──────────────────────────────────────────────────

class TestKernelProperties:

    @pytest.fixture
    def X(self):
        return np.random.RandomState(0).randn(20, 4)

    def is_psd(self, K, tol=1e-6):
        return np.all(np.linalg.eigvalsh(K) >= -tol)

    def test_linear_symmetric(self, X):
        K = linear_kernel(X, X)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_linear_psd(self, X):
        assert self.is_psd(linear_kernel(X, X))

    def test_rbf_symmetric(self, X):
        K = rbf_kernel(X, X, gamma=0.5)
        np.testing.assert_allclose(K, K.T, atol=1e-10)

    def test_rbf_psd(self, X):
        assert self.is_psd(rbf_kernel(X, X, gamma=0.5))

    def test_rbf_diagonal_is_one(self, X):
        K = rbf_kernel(X, X, gamma=1.0)
        np.testing.assert_allclose(np.diag(K), np.ones(len(X)), atol=1e-10)

    def test_poly_psd(self, X):
        assert self.is_psd(polynomial_kernel(X, X, degree=2, coef0=1.0))

    def test_rbf_cross_shape(self):
        X = np.random.randn(10, 3)
        Y = np.random.randn(7, 3)
        assert rbf_kernel(X, Y, gamma=1.0).shape == (10, 7)


# ── SVM correctness ────────────────────────────────────────────────────

class TestSVMCorrectness:

    @pytest.fixture
    def separable(self):
        rng = np.random.RandomState(42)
        X = np.vstack([rng.randn(40, 2) + 3, rng.randn(40, 2) - 3])
        y = np.array([1.0] * 40 + [-1.0] * 40)
        return X, y

    @pytest.fixture
    def circles(self):
        from sklearn.datasets import make_circles
        X, y = make_circles(n_samples=120, noise=0.05, factor=0.4, random_state=0)
        return X, np.where(y == 0, -1, 1).astype(float)

    def test_linear_on_separable(self, separable):
        X, y = separable
        svm = KernelSVM(kernel="linear", C=1.0, max_iter=300)
        svm.fit(X, y)
        assert svm.score(X, y) >= 0.95

    def test_rbf_on_circles(self, circles):
        X, y = circles
        svm = KernelSVM(kernel="rbf", gamma=1.0, C=1.0, max_iter=300)
        svm.fit(X, y)
        assert svm.score(X, y) >= 0.90

    def test_linear_fails_on_circles(self, circles):
        X, y = circles
        svm = KernelSVM(kernel="linear", C=1.0, max_iter=300)
        svm.fit(X, y)
        assert svm.score(X, y) < 0.75  # expected to fail

    def test_predict_is_plus_minus_one(self, circles):
        X, y = circles
        svm = KernelSVM(kernel="rbf", gamma=1.0, C=1.0)
        svm.fit(X, y)
        assert set(np.unique(svm.predict(X))).issubset({-1.0, 1.0})

    def test_sign_matches_decision_function(self, separable):
        X, y = separable
        svm = KernelSVM(kernel="rbf", gamma=1.0, C=1.0)
        svm.fit(X, y)
        np.testing.assert_array_equal(np.sign(svm.decision_function(X)), svm.predict(X))

    def test_invalid_labels_raise(self):
        X = np.random.randn(10, 2)
        y = np.array([0, 1] * 5)
        with pytest.raises(ValueError, match="Labels must be -1 or \\+1"):
            KernelSVM().fit(X, y)

    def test_unfitted_raises(self):
        with pytest.raises(RuntimeError):
            KernelSVM().decision_function(np.random.randn(5, 2))


# ── Sklearn comparison ─────────────────────────────────────────────────

class TestVsSklearn:

    def test_rbf_accuracy_close_to_sklearn(self):
        from sklearn.svm import SVC
        from sklearn.datasets import make_circles
        from sklearn.preprocessing import StandardScaler

        X, y = make_circles(n_samples=200, noise=0.1, factor=0.4, random_state=42)
        y_svm = np.where(y == 0, -1, 1).astype(float)
        X = StandardScaler().fit_transform(X)

        our = KernelSVM(kernel="rbf", gamma=1.0, C=1.0, max_iter=300)
        our.fit(X, y_svm)

        sk = SVC(kernel="rbf", gamma=1.0, C=1.0)
        sk.fit(X, y_svm)

        gap = abs(our.score(X, y_svm) - sk.score(X, y_svm))
        assert gap < 0.10, f"Accuracy gap too large: {gap:.3f}"
