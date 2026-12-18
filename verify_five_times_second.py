#!/usr/bin/env python3
"""Second, separately written check of the five-time computation (Appendix H of the paper).

    python verify_five_times_second.py        about 15 seconds; needs numpy

It shares no code with verify_paper1.py. Everything that decides the answer uses exact rational numbers;
floating point is used only to propose a decomposition Y = Y1 - Y2, which is then tested exactly.
"""
from fractions import Fraction as F
import itertools, math
import numpy as np


def mat(rows):
    return np.array([[F(x) for x in r] for r in rows], dtype=object)


I2, X, Z = mat([[1, 0], [0, 1]]), mat([[0, 1], [1, 0]]), mat([[1, 0], [0, -1]])
W = mat([[0, 1], [-1, 0]])                       # W = i*sigma_y, so sigma_y x sigma_y = -(W x W)
S = mat([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def kron(*ms):
    out = mat([[1]])
    for m in ms:
        out = np.kron(out, m)
    return out


def J(l1, l2, l3, t):                            # the operator J_p
    return (kron(I2, I2) + kron(I2, Z) * t + kron(X, X) * l1 - kron(W, W) * l2 + kron(Z, Z) * l3) * F(1, 2)


def Y_of(p):                                     # the five-time operator Y(p), step by step
    R = kron(*[I2] * 5) * F(1, 2)
    for k, j in enumerate([S, J(*p), S, S]):
        E = kron(*[I2] * k, j, *[I2] * (3 - k))
        R = (R.dot(E) + E.dot(R)) * F(1, 2)
    return R


ORIGIN = Y_of((F(0),) * 4)
SLOPE = [Y_of(tuple(F(int(i == j)) for j in range(4))) - ORIGIN for i in range(4)]


def Y(p):                                        # Y is affine in p
    return ORIGIN + sum((SLOPE[i] * p[i] for i in range(4)), ORIGIN * 0)


def positive_definite(M):                        # all pivots of exact Gaussian elimination are positive
    A = [list(r) for r in M]
    for k in range(len(A)):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            if A[i][k] != 0:
                c = A[i][k] / A[k][k]
                for j in range(k, len(A)):
                    A[i][j] -= c * A[k][j]
    return True


def proved(p):                                   # exact proof that 2*lambda_max(D) < 15/2
    y = Y(p)
    w, v = np.linalg.eigh(y.astype(float))
    f = (v * np.maximum(w, 0)) @ v.T
    y1 = np.array([[F(round(f[min(i, j), max(i, j)] * 2 ** 24), 2 ** 24) for j in range(32)] for i in range(32)], dtype=object)
    for i in range(32):
        y1[i, i] += F(1, 2 ** 18)
    y2 = y1 - y
    if not (positive_definite(y1) and positive_definite(y2)):
        return False
    s = y1 + y2
    D = [[sum(s[i * 16 + k, j * 16 + k] for k in range(16)) for j in range(2)] for i in range(2)]
    return positive_definite([[F(15, 4) * (i == j) - D[i][j] for j in range(2)] for i in range(2)])


def tau_up(a, b):                                # rational number that is at least tau_max
    v = (1 - (1 - a) ** 2) * (1 - (1 - b) ** 2)
    t = F(1) if v == 1 else F(math.ceil(math.sqrt(float(v)) * 2 ** 16) + 1, 2 ** 16)
    assert t * t >= v
    return t


if __name__ == "__main__":
    q = (F(3, 8), F(1, 4), F(-1, 2), F(5, 16))
    assert (Y(q) == Y_of(q)).all()
    h, cells, divided = F(1, 8), [], 0
    todo = [(i * h, j * h, h) for i in range(8) for j in range(8) if (i, j) != (0, 0)]
    while todo:
        a, b, s = todo.pop()
        t = tau_up(a + s, b + s)
        if all(proved((1 - x, 1 - y, (1 - x) * (1 - y), t)) for x in (a, a + s) for y in (b, b + s)):
            cells.append((a, b, s))
        else:
            divided += 1
            assert s > F(1, 100), "a cell could not be proved"
            s /= 2
            todo += [(a + i * s, b + j * s, s) for i in (0, 1) for j in (0, 1)]
    area = sum(s * s for _, _, s in cells)
    overlap = any(max(a, c) < min(a + s, c + r) and max(b, d) < min(b + s, d + r)
                  for (a, b, s), (c, d, r) in itertools.combinations(cells, 2))
    near = [proved((1 + h * u, 1 + h * w, 1 + h * (-(1 + k) + e), 2 * h))
            for k in (0, 1) for e in (F(0), h) for u, w in ((-1, -k), (-k, -1))]
    controls = [proved((F(1), F(1), F(1), F(0))), proved((F(-1), F(-1), F(1), F(0)))]
    print("cells proved:", len(cells), " squares divided:", divided, " total area:", area, " overlap:", overlap)
    print("points near the identity proved:", sum(near), "of", len(near))
    print("controls at unitary channels, must be False:", controls)
    good = area == F(63, 64) and not overlap and all(near) and not any(controls)
    print("ALL CHECKS PASSED" if good else "FAILED")
