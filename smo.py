"""
smo.py — Sequential Minimal Optimization solver.

The SVM dual problem:
    maximize  sum_i alpha_i - (1/2) sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)
    subject to  0 <= alpha_i <= C
                sum_i alpha_i y_i = 0

Why SMO? You cannot optimize one alpha at a time — the equality constraint
means changing a single alpha always violates it. The minimum working set
size is 2. SMO picks exactly 2 alphas and solves analytically each step.
"""

import numpy as np


class SMOSolver:

    def __init__(self, C, tol, max_iter, kernel_fn):
        self.C = C
        self.tol = tol
        self.max_iter = max_iter
        self.kernel_fn = kernel_fn

    def fit(self, X, y):
        n = X.shape[0]
        alphas = np.zeros(n)
        b = 0.0

        # Precompute full kernel matrix — O(n^2 d), the floor cost
        K = self.kernel_fn(X, X)

        # Error cache: E_i = f(x_i) - y_i, updated incrementally
        errors = self._compute_errors(alphas, y, K, b)

        n_iter = 0
        num_changed = 0
        examine_all = True

        while num_changed > 0 or examine_all:
            num_changed = 0

            if examine_all:
                indices = range(n)
            else:
                indices = np.where((alphas > 0) & (alphas < self.C))[0]

            for i in indices:
                num_changed += self._examine_example(i, alphas, y, K, b, errors)

            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True

            n_iter += 1
            if n_iter >= self.max_iter:
                break

        sv_mask = alphas > 1e-8
        return alphas, b, sv_mask

    def _compute_errors(self, alphas, y, K, b):
        return (alphas * y) @ K + b - y

    def _examine_example(self, i2, alphas, y, K, b, errors):
        y2 = y[i2]
        alpha2 = alphas[i2]
        E2 = errors[i2]
        r2 = E2 * y2

        if (r2 < -self.tol and alpha2 < self.C) or (r2 > self.tol and alpha2 > 0):
            non_bound = np.where((alphas > 0) & (alphas < self.C))[0]

            # Heuristic 1: maximize |E1 - E2|
            if len(non_bound) > 1:
                i1 = non_bound[int(np.argmax(np.abs(errors[non_bound] - E2)))]
                if self._take_step(i1, i2, alphas, y, K, b, errors):
                    return 1

            # Heuristic 2: loop non-bound
            np.random.shuffle(non_bound)
            for i1 in non_bound:
                if self._take_step(i1, i2, alphas, y, K, b, errors):
                    return 1

            # Heuristic 3: loop all
            for i1 in np.random.permutation(len(alphas)):
                if self._take_step(i1, i2, alphas, y, K, b, errors):
                    return 1

        return 0

    def _take_step(self, i1, i2, alphas, y, K, b, errors):
        if i1 == i2:
            return False

        alpha1, alpha2 = alphas[i1], alphas[i2]
        y1, y2 = y[i1], y[i2]
        E1, E2 = errors[i1], errors[i2]
        s = y1 * y2

        # Box constraints for alpha2
        if s == -1:
            L = max(0, alpha2 - alpha1)
            H = min(self.C, self.C + alpha2 - alpha1)
        else:
            L = max(0, alpha1 + alpha2 - self.C)
            H = min(self.C, alpha1 + alpha2)

        if L >= H:
            return False

        k11, k12, k22 = K[i1, i1], K[i1, i2], K[i2, i2]
        eta = k11 + k22 - 2 * k12

        if eta > 0:
            alpha2_new = np.clip(alpha2 + y2 * (E1 - E2) / eta, L, H)
        else:
            return False

        if abs(alpha2_new - alpha2) < 1e-5 * (alpha2_new + alpha2 + 1e-10):
            return False

        alpha1_new = alpha1 + s * (alpha2 - alpha2_new)

        # Update bias
        b1 = b - E1 - y1 * (alpha1_new - alpha1) * k11 - y2 * (alpha2_new - alpha2) * k12
        b2 = b - E2 - y1 * (alpha1_new - alpha1) * k12 - y2 * (alpha2_new - alpha2) * k22

        if 0 < alpha1_new < self.C:
            b_new = b1
        elif 0 < alpha2_new < self.C:
            b_new = b2
        else:
            b_new = (b1 + b2) / 2

        # Commit
        d1 = alpha1_new - alpha1
        d2 = alpha2_new - alpha2
        alphas[i1] = alpha1_new
        alphas[i2] = alpha2_new
        errors += y1 * d1 * K[i1] + y2 * d2 * K[i2] + (b_new - b)

        return True
