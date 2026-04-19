# Kernel SVM from Scratch

A clean implementation of kernel Support Vector Machines with Sequential Minimal Optimization (SMO), built from first principles — no sklearn under the hood.

---

## Folder Structure

```
kernel-svm/
├── kernel_svm/                  ← importable Python package
│   ├── __init__.py              ← exposes KernelSVM and kernel functions
│   ├── kernels.py               ← linear, poly, rbf, sigmoid kernels
│   ├── smo.py                   ← SMO solver (the optimization engine)
│   └── svm.py                   ← KernelSVM class (public API)
│
├── notebooks/                   ← start here (portfolio-facing)
│   ├── 01_kernels_and_math.ipynb
│   └── 02_benchmarks_and_results.ipynb
│
├── benchmarks/
│   └── complexity_benchmark.py  ← standalone timing script
│
├── visualizations/
│   └── plot_decision_boundaries.py
│
├── tests/
│   ├── __init__.py
│   └── test_kernel_svm.py
│
├── setup.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/kernel-svm.git
cd kernel-svm
pip install -e .          # installs kernel_svm as a package
pip install -r requirements.txt

# 2. Run notebooks
jupyter notebook notebooks/

# 3. Run tests
pytest tests/ -v

# 4. Run benchmarks
python benchmarks/complexity_benchmark.py
```

---

## Usage

```python
import numpy as np
from kernel_svm import KernelSVM
from sklearn.datasets import make_circles

X, y = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=42)
y = np.where(y == 0, -1, 1)  # SVM uses {-1, +1} labels

svm = KernelSVM(kernel='rbf', gamma=1.0, C=1.0)
svm.fit(X, y)
print(svm)
# KernelSVM(kernel='rbf', C=1.0, n_support=38, fit_time=0.21s)

print(svm.score(X, y))       # accuracy
scores = svm.decision_function(X)  # signed distance to boundary
```

---

## Kernels

| Kernel | Formula | Implicit Space |
|--------|---------|---------------|
| Linear | $x^\top y$ | $\mathbb{R}^d$ |
| Polynomial | $(x^\top y + c)^p$ | All monomials up to degree $p$ |
| RBF | $\exp(-\gamma\|x-y\|^2)$ | Infinite-dimensional RKHS |
| Sigmoid | $\tanh(\gamma x^\top y + c)$ | Neural-net-like (not always Mercer) |

---

## The Math

**Dual problem:**
$$\max_\alpha \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j K(x_i, x_j) \quad \text{s.t.} \quad 0 \leq \alpha_i \leq C, \quad \sum_i \alpha_i y_i = 0$$

**Prediction (representer theorem):**
$$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$

The key: $\phi(x)$ is never computed explicitly. Only $K(x_i, x_j)$ is needed.
