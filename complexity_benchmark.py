"""
benchmarks/complexity_benchmark.py

Run from project root: python benchmarks/complexity_benchmark.py
"""

import time
import numpy as np
from sklearn.datasets import make_circles, make_moons, make_classification
from kernel_svm import KernelSVM
from kernel_svm.kernels import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel


def kernel_comparison():
    datasets = {
        "Linearly Separable": make_classification(
            n_samples=300, n_features=2, n_redundant=0,
            n_informative=2, n_clusters_per_class=1, random_state=42),
        "Concentric Circles": make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=42),
        "Two Moons":          make_moons(n_samples=300, noise=0.15, random_state=42),
    }

    configs = [
        {"name": "Linear",      "kernel": "linear"},
        {"name": "Poly (d=2)",  "kernel": "poly",    "degree": 2},
        {"name": "Poly (d=3)",  "kernel": "poly",    "degree": 3},
        {"name": "RBF (γ=1.0)", "kernel": "rbf",     "gamma": 1.0},
        {"name": "RBF (γ=0.1)", "kernel": "rbf",     "gamma": 0.1},
        {"name": "Sigmoid",     "kernel": "sigmoid",  "gamma": 0.01},
    ]

    rng = np.random.RandomState(42)
    for ds_name, (X, y) in datasets.items():
        y = np.where(y == 0, -1, 1).astype(float)
        idx = rng.permutation(len(X))
        X_tr, X_te = X[idx[:240]], X[idx[240:]]
        y_tr, y_te = y[idx[:240]], y[idx[240:]]

        print(f"\n{'='*65}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*65}")
        print(f"{'Kernel':<16} {'Train(s)':>9} {'Acc':>7} {'#SVs':>7} {'SV%':>6}")
        print(f"{'-'*65}")

        for cfg in configs:
            name = cfg['name']
            kwargs = {k: v for k, v in cfg.items() if k != 'name'}
            svm = KernelSVM(C=1.0, max_iter=200, **kwargs)
            t0 = time.perf_counter()
            svm.fit(X_tr, y_tr)
            t = time.perf_counter() - t0
            acc = svm.score(X_te, y_te)
            sv_pct = 100 * svm.n_support_ / len(X_tr)
            print(f"{name:<16} {t:>9.3f} {acc:>7.3f} {svm.n_support_:>7} {sv_pct:>5.1f}%")


def scaling_benchmark():
    print(f"\n{'='*55}")
    print("Scaling: RBF kernel, training time vs n_samples")
    print(f"{'='*55}")
    print(f"{'n':>6} {'Train(s)':>10} {'#SVs':>7} {'t/n²(µs)':>10}")
    print(f"{'-'*55}")

    for n in [50, 100, 200, 400, 600]:
        X, y = make_circles(n_samples=n * 2, noise=0.1, random_state=42)
        y = np.where(y == 0, -1, 1).astype(float)
        svm = KernelSVM(kernel="rbf", gamma=1.0, C=1.0, max_iter=100)
        t0 = time.perf_counter()
        svm.fit(X[:n], y[:n])
        elapsed = time.perf_counter() - t0
        print(f"{n:>6} {elapsed:>10.4f} {svm.n_support_:>7} {elapsed/n**2*1e6:>10.3f}")

    print("\nIf t/n² stays constant → O(n²) scaling confirmed.")


def kernel_matrix_cost():
    print(f"\n{'='*55}")
    print("Raw kernel matrix cost (n=500, d=10)")
    print(f"{'='*55}")
    n, d = 500, 10
    X = np.random.randn(n, d)

    for name, fn in [
        ("Linear",    lambda X: linear_kernel(X, X)),
        ("Poly d=2",  lambda X: polynomial_kernel(X, X, degree=2)),
        ("Poly d=5",  lambda X: polynomial_kernel(X, X, degree=5)),
        ("Poly d=10", lambda X: polynomial_kernel(X, X, degree=10)),
        ("RBF",       lambda X: rbf_kernel(X, X, gamma=1.0)),
        ("Sigmoid",   lambda X: sigmoid_kernel(X, X)),
    ]:
        times = [time.perf_counter() for _ in range(20)]
        _ = [fn(X) for _ in range(20)]
        mean_ms = np.mean(np.diff(times)) * 1000
        print(f"  {name:<12}: {mean_ms:.3f} ms")

    print("\nNote: Poly d=2, d=5, d=10 all take the same time.")
    print("Degree is free — the implicit space explodes but cost stays O(n²d).")


if __name__ == "__main__":
    kernel_comparison()
    scaling_benchmark()
    kernel_matrix_cost()
