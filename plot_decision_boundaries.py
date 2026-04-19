"""
visualizations/plot_decision_boundaries.py

Run from project root: python visualizations/plot_decision_boundaries.py
Saves: visualizations/decision_boundaries.png
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_classification
from kernel_svm import KernelSVM


def plot_boundary(ax, svm, X, y, title):
    x0_min, x0_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x1_min, x1_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x0_min, x0_max, 200),
                         np.linspace(x1_min, x1_max, 200))
    Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax.contourf(xx, yy, Z, levels=50, cmap="RdBu_r", alpha=0.4, vmin=-2, vmax=2)
    ax.contour(xx, yy, Z, levels=[0],    colors="#1f77b4", linewidths=2.5)
    ax.contour(xx, yy, Z, levels=[-1,1], colors="#d62728", linewidths=1.2, linestyles="--")

    clr = np.where(y == 1, "#2ca02c", "#d62728")
    ax.scatter(X[:, 0], X[:, 1], c=clr, s=22, zorder=5, edgecolors="white", lw=0.4)
    ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
               s=100, facecolors="none", edgecolors="black", lw=1.5, zorder=6)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])


datasets = [
    ("Linear",   make_classification(n_samples=200, n_features=2, n_redundant=0,
                                      n_informative=2, n_clusters_per_class=1, random_state=42)),
    ("Circles",  make_circles(n_samples=200, noise=0.1, factor=0.4, random_state=42)),
    ("Moons",    make_moons(n_samples=200, noise=0.15, random_state=42)),
]

kernels = [
    ("Linear",     {"kernel": "linear"}),
    ("Poly (d=2)", {"kernel": "poly", "degree": 2}),
    ("RBF (γ=1)",  {"kernel": "rbf",  "gamma": 1.0}),
    ("Sigmoid",    {"kernel": "sigmoid", "gamma": 0.01}),
]

fig, axes = plt.subplots(len(datasets), len(kernels), figsize=(14, 9))
fig.suptitle("Kernel SVM Decision Boundaries\n"
             "blue=boundary, dashed=margin, circles=support vectors",
             fontsize=13, fontweight="bold")

for row, (ds_name, (X, y)) in enumerate(datasets):
    y_svm = np.where(y == 0, -1, 1).astype(float)
    for col, (k_name, kwargs) in enumerate(kernels):
        ax = axes[row, col]
        svm = KernelSVM(C=1.0, max_iter=300, **kwargs)
        svm.fit(X, y_svm)
        acc = svm.score(X, y_svm)
        title = f"{k_name} | {ds_name}\nacc={acc:.2f}, sv={svm.n_support_}"
        plot_boundary(ax, svm, X, y_svm, title)

plt.tight_layout()
out = "visualizations/decision_boundaries.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
plt.show()
