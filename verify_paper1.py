#!/usr/bin/env python3
"""Checks for the paper "Unitary evolution maximises temporal negativity at many times".

    python verify_paper1.py            all quick checks, including the exact five-time certificate
    python verify_paper1.py --growth   also recompute the growth-rate table (a few minutes, 2 GB)
    python verify_paper1.py --search   also rerun the numerical searches quoted in the last section

Labels such as "App. D / Lemma 4.1" name the place in the two-column version and in the version
with numbered theorems.

Needs Python 3.9+ and numpy; --search also needs scipy.
Only PART C (the five-time certificate) is part of a proof. It uses floating point only to GUESS
certificates; every guess is then verified in exact integer arithmetic.
The other parts test statements that the paper proves by hand.
"""
import itertools, math, sys, time
from fractions import Fraction as Fr
import numpy as np

rng = np.random.default_rng(2026)
T0 = time.time()
FAILED = []


def report(name, ok, info=""):
    if not ok:
        FAILED.append(name)
    print(f"[{'ok' if ok else 'FAILED'}] {name}  {info}", flush=True)


# ---------------------------------------------------------------- basic objects
def swap(d):
    S = np.zeros((d * d, d * d))
    for i in range(d):
        for j in range(d):
            S[j * d + i, i * d + j] = 1
    return S


def random_channel(d, k):
    G = rng.normal(size=(k * d, d)) + 1j * rng.normal(size=(k * d, d))
    Q, _ = np.linalg.qr(G)
    return [Q[i * d:(i + 1) * d] for i in range(k)]


def identity(d):
    return [np.eye(d)]


def mixed_unitary(d, k):
    p = rng.dirichlet(np.ones(k))
    return [math.sqrt(q) * random_channel(d, 1)[0] for q in p]


def jam(K, d):
    S = swap(d)
    return sum(np.kron(np.eye(d), k) @ S @ np.kron(np.eye(d), k.conj().T) for k in K)


def pdm(rho, chain):
    d = rho.shape[0]
    R = rho.astype(complex)
    for m, K in enumerate(chain, 1):
        A = np.kron(R, np.eye(d))
        Jm = np.kron(np.eye(d ** (m - 1)), jam(K, d))
        R = (A @ Jm + Jm @ A) / 2
    return R


def norm1(H):
    return float(np.abs(np.linalg.eigvalsh((H + H.conj().T) / 2)).sum())


def P(n, d):
    return norm1(pdm(np.eye(d) / d, [identity(d)] * (n - 1)))


def random_state(d):
    G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = G @ G.conj().T
    return r / np.trace(r).real


# ---------------------------------------------------------------- PART A: exact formula
def coxeter(n):
    """All Coxeter elements as tuples c with c[i] the image of i."""
    s = [list(range(n)) for _ in range(n - 1)]
    for m in range(n - 1):
        s[m][m], s[m][m + 1] = m + 1, m
    out = set()
    for order in itertools.permutations(range(n - 1)):
        c = list(range(n))
        for m in order:
            c = [s[m][v] for v in c]
        out.add(tuple(c))
    return out


def standard_tableaux(shape):
    n = sum(shape)
    def rec(t, sh):
        k = sum(sh)
        if k == n:
            yield dict(t)
            return
        for r in range(len(shape)):
            if sh[r] < shape[r] and (r == 0 or sh[r - 1] > sh[r]):
                t[k + 1] = (r, sh[r]); sh[r] += 1
                yield from rec(t, sh)
                sh[r] -= 1; del t[k + 1]
    yield from rec({}, [0] * len(shape))


def seminormal(shape):
    """Young's seminormal matrices of s_1..s_{n-1}, exact rationals."""
    n = sum(shape)
    T = list(standard_tableaux(shape))
    key = {tuple(sorted(t.items())): i for i, t in enumerate(T)}
    mats = []
    for m in range(1, n):
        M = [[Fr(0)] * len(T) for _ in T]
        for i, t in enumerate(T):
            (r1, c1), (r2, c2) = t[m], t[m + 1]
            dist = (c2 - r2) - (c1 - r1)
            M[i][i] = Fr(1, dist)
            u = dict(t); u[m], u[m + 1] = t[m + 1], t[m]
            j = key.get(tuple(sorted(u.items())))
            if j is not None:
                M[j][i] = Fr(1) if i < j else 1 - Fr(1, dist * dist)
        mats.append(M)
    return mats


def mul(A, B):
    return [[sum(a * b for a, b in zip(r, c)) for c in zip(*B)] for r in A]


def charpoly(M):
    """Coefficients, leading first (Faddeev-LeVerrier, exact)."""
    n = len(M); c = [Fr(1)]; N = [[Fr(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        N = mul(M, N)
        for i in range(n):
            N[i][i] += c[-1]
        MN = mul(M, N)
        c.append(-sum(MN[i][i] for i in range(n)) / k)
    return c


def polymul(*ps):
    out = [Fr(1)]
    for p in ps:
        new = [Fr(0)] * (len(out) + len(p) - 1)
        for i, a in enumerate(out):
            for j, b in enumerate(p):
                new[i + j] += a * Fr(b)
        out = new
    return out


def root(x, k=1):
    return [[1, -Fr(x)]] * k


def dimV(shape, d):
    num = den = 1
    conj = [sum(1 for r in shape if r > c) for c in range(shape[0])]
    for r, L in enumerate(shape):
        for c in range(L):
            num *= d + c - r
            den *= (L - c - 1) + (conj[c] - r - 1) + 1
    return num // den if num % den == 0 else Fr(num, den)


def part_A():
    print("\nPART A: Coxeter average and exact formula")
    for n in range(2, 8):
        C = coxeter(n)
        cross = all(sum(c[i] >= m for i in range(m)) == 1 for c in C for m in range(1, n))
        if len(C) != 2 ** (n - 2) or not cross:
            report(f"Coxeter elements n={n}", False)
    report("number of Coxeter elements is 2^(n-2), n=2..7", True)
    err = 0
    for d, n in [(2, 3), (2, 5), (2, 6), (3, 3), (3, 4)]:
        x = np.zeros((d ** n, d ** n))
        for c in coxeter(n):
            for idx in itertools.product(range(d), repeat=n):
                o = [0] * n
                for i in range(n):
                    o[c[i]] = idx[i]
                a = sum(v * d ** (n - 1 - i) for i, v in enumerate(idx))
                b = sum(v * d ** (n - 1 - i) for i, v in enumerate(o))
                x[b, a] += 1
        x /= 2 ** (n - 2)
        err = max(err, abs(pdm(np.eye(d) / d, [identity(d)] * (n - 1)) - x / d).max())
    report("App. B / Theorem 3.1: R_n is the Coxeter average", err < 1e-12, f"max error {err:.1e}")
    q = [1, -Fr(1, 4), -Fr(1, 16)]                     # roots (1 +- sqrt 5)/8
    claims = {(3,): root(1), (2, 1): root(-Fr(1, 2), 2), (4,): root(1),
              (3, 1): root(-Fr(1, 2), 2) + root(0), (2, 2): root(Fr(1, 2)) + root(-Fr(1, 2)), (5,): root(1),
              (4, 1): root(-Fr(1, 2), 2) + root(Fr(1, 4)) + root(-Fr(1, 4)),
              (3, 2): root(-Fr(1, 2)) + root(Fr(1, 4), 3) + root(-Fr(1, 4)),
              (3, 1, 1): root(Fr(1, 4), 2) + [q, q]}
    ok = True
    for shape, factors in claims.items():
        s = seminormal(shape); x = s[0]
        for m in s[1:]:
            A, B = mul(x, m), mul(m, x)
            x = [[(a + b) / 2 for a, b in zip(r, t)] for r, t in zip(A, B)]
        ok &= charpoly(x) == polymul(*factors)
    report("App. B / Table 1: characteristic polynomials (exact rationals)", ok)
    r5 = math.sqrt(5)
    F = {2: lambda d: d, 3: lambda d: (2 * d * d + 1) / 3, 4: lambda d: (5 * d ** 3 + 7 * d) / 12,
         5: lambda d: ((32 + 3 * r5) * d ** 4 + (100 - 15 * r5) * d * d + 12 * (r5 - 1)) / 120}
    err = max(abs(F[n](d) - P(n, d)) for n in F for d in (2, 3, 4) if d ** n <= 1024)
    report("closed formulas for P_2..P_5 against diagonalisation", err < 1e-9, f"max error {err:.1e}")
    t = {(5,): 1, (4, 1): 1.5, (3, 2): 1.5, (3, 1, 1): (1 + r5) / 2, (2, 2, 1): 1.5, (2, 1, 1, 1): 1.5, (1,) * 5: 1}
    err = max(abs(sum(v * dimV(s, d) for s, v in t.items()) / d - F[5](d)) for d in range(1, 9))
    report("P_5 from the table for d=1..8", err < 1e-9, f"max error {err:.1e}")
    print("     negativity for d=2, n=2..7:", [round((P(n, 2) - 1) / 2, 4) for n in range(2, 8)])
    err = 0
    for d in (2, 3):
        Tn = [d, d * d]
        for n in range(3, 8 if d == 2 else 6):
            Tn.append((d * Tn[-1] + Tn[-2]) / 2)
            x = d * pdm(np.eye(d) / d, [identity(d)] * (n - 1))
            err = max(err, abs(np.trace(x @ x).real - Tn[-1]))
    report("App. C / Lemma 3.3: recursion for Tr x_n^2", err < 1e-8, f"max error {err:.1e}")
    ok = all(P(m + n, 2) >= P(m, 2) * P(n, 2) - 1e-9 for m in range(1, 5) for n in range(1, 5) if m + n <= 8)
    report("App. C / Theorem 3.4: P_{m+n} >= P_m P_n for d=2, m+n<=8", ok)


# ---------------------------------------------------------------- PART B: the theorems on random channels
def part_dephasing():
    """Two dephasing steps: N = h/2 with h the largest root of h^3 - (m^2+v^2+m^2 v^2) h - 2 m^2 v^2."""
    worst = 0
    for m in np.linspace(0, 1, 11):
        for v in np.linspace(0, 1, 11):
            ch = [[np.sqrt((1 + x) / 2) * np.eye(2), np.sqrt((1 - x) / 2) * np.diag([1.0, -1.0])] for x in (m, v)]
            h = max(np.linalg.eigvalsh(np.array([[0, m, m * v], [m, 0, v], [m * v, v, 0]])))
            cubic = h ** 3 - (m * m + v * v + m * m * v * v) * h - 2 * m * m * v * v
            worst = max(worst, abs((norm1(pdm(np.eye(2) / 2, ch)) - 1) / 2 - h / 2), abs(cubic))
    report("Eqs. (18) and (19), two-column version: two dephasing steps", worst < 1e-12, f"max error {worst:.1e}")

    worst = 0
    for y in np.linspace(0, 1, 101):
        K = [np.diag([1, np.sqrt(1 - y)]), np.array([[0, np.sqrt(y)], [0, 0]])]
        worst = max(worst, abs((norm1(pdm(np.eye(2) / 2, [K, [np.eye(2)]])) - 1) / 2
                               - (3 + np.sqrt(9 - 8 * y)) / 8 - max(0, (1 - 2 * y) / 4)))
        worst = max(worst, abs((norm1(pdm(np.diag([y, 1 - y]), [[np.eye(2)]] * 2)) - 1) / 2
                               - (1 + np.sqrt(2 + y * y) + np.sqrt(2 + (1 - y) ** 2)) / 4))
    report("App. K, two-column version: decay in the first step, and the dependence on the input", worst < 1e-12, f"max error {worst:.1e}")


def part_B():
    print("\nPART B: theorems of Sections 4 and 5 on random channels")
    err = 0
    for d, n in [(2, 4), (3, 3), (3, 4)]:
        for _ in range(10):
            rho = random_state(d); U = [np.eye(d)] + [random_channel(d, 1)[0] for _ in range(n - 1)]
            ch = [random_channel(d, 2) for _ in range(n - 1)]
            new = [[U[m + 1] @ k @ U[m].conj().T for k in ch[m]] for m in range(n - 1)]
            W = np.eye(1)
            for u in U:
                W = np.kron(W, u)
            err = max(err, abs(W @ pdm(rho, ch) @ W.conj().T - pdm(rho, new)).max())
    report("App. A / Lemma 2.2: change of local bases", err < 1e-12, f"max error {err:.1e}")
    err = 0
    for d, n in [(2, 3), (2, 5), (3, 3), (3, 4)]:
        for _ in range(10):
            ch = [random_channel(d, 2) for _ in range(n - 1)]
            A = pdm(np.eye(d) / d, [identity(d)] + ch[1:]); D = d ** (n - 1)
            B = sum(np.kron(k.conj().T, np.eye(D)) @ A @ np.kron(k, np.eye(D)) for k in ch[0])
            err = max(err, abs(B - pdm(np.eye(d) / d, ch)).max())
    report("Eq. (21) / Equation (10): first channel moved to factor 1", err < 1e-12, f"max error {err:.1e}")

    sx, sy, sz = np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([1, -1]) / 2
    err = 0
    for n in range(2, 8):
        x = 2 * pdm(np.eye(2) / 2, [identity(2)] * (n - 1)); I = np.eye(2 ** n)
        def cas(sites):
            out = 0
            for o in (sx, sy, sz):
                t = sum(np.kron(np.kron(np.eye(2 ** i), o), np.eye(2 ** (n - 1 - i))) for i in sites)
                out = out + t @ t
            return out
        for m in range(1, n):
            a, b = m / 2, (n - m) / 2; J = abs(a - b)
            h = [cas(range(m)) - a * (a + 1) * I, cas(range(m, n)) - b * (b + 1) * I, cas(range(n)) - J * (J + 1) * I]
            w, v = np.linalg.eigh(sum(q @ q for q in h)); V = v[:, w < 1e-8]
            assert V.shape[1] == round(2 * J + 1)
            err = max(err, abs(V.conj().T @ x @ V + np.eye(V.shape[1]) / max(m, n - m)).max())
    report("App. D / Lemma 4.1: expectation value is -1/max(m,n-m), n<=7", err < 1e-12, f"max error {err:.1e}")

    worst = -9
    for d, n, N in [(2, 3, 300), (2, 4, 200), (2, 5, 100), (3, 3, 200), (3, 4, 60), (4, 3, 60)]:
        for _ in range(N):
            ch = [random_channel(d, rng.integers(1, 4))] + [mixed_unitary(d, rng.integers(1, 4)) for _ in range(n - 3)]
            ch += [random_channel(d, rng.integers(1, 4))]
            worst = max(worst, norm1(pdm(np.eye(d) / d, ch)) - P(n, d))
    report("App. E / Theorem 4.4: first and last channel arbitrary", worst < 1e-9, f"largest excess {worst:.1e}")
    worst = -9
    for n, N in [(3, 300), (4, 300), (5, 150), (6, 60)]:
        for _ in range(N):
            rho = random_state(2)
            ch = [mixed_unitary(2, 2) for _ in range(n - 3)] + [random_channel(2, rng.integers(1, 4)) for _ in range(2)]
            worst = max(worst, norm1(pdm(rho, ch)) - norm1(pdm(rho, [identity(2)] * (n - 1))))
    report("App. F / Theorem 5.3(a): qubit, any input, last two arbitrary", worst < 1e-9, f"largest excess {worst:.1e}")
    worst = -9
    for n, N in [(4, 600), (5, 300), (6, 60)]:
        for _ in range(N):
            ch = [random_channel(2, rng.integers(1, 4))] + [mixed_unitary(2, 2) for _ in range(n - 4)]
            ch += [random_channel(2, rng.integers(1, 4)) for _ in range(2)]
            worst = max(worst, norm1(pdm(np.eye(2) / 2, ch)) - P(n, 2))
    report("App. G / Theorem 5.3(b): first and last two arbitrary", worst < 1e-9, f"largest excess {worst:.1e}")
    worst = max(norm1(pdm(np.eye(2) / 2, [random_channel(2, rng.integers(1, 4)) for _ in range(4)])) - P(5, 2) for _ in range(600))
    report("App. H / Theorem 5.5: five times, all channels", worst < 1e-9, f"largest excess {worst:.1e}")

    # the lift through the symmetric subspace
    s2 = math.sqrt(.5); Q = np.array([[1, 0, 0], [0, s2, 0], [0, s2, 0], [0, 0, 1]])
    C = lambda X: Q.T @ np.kron(X, np.eye(2)) @ Q
    err = 0
    for _ in range(300):
        t1, t2 = rng.uniform(0, 2 * np.pi, 2); c1, s1, c2, s_2 = np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)
        p1, p2 = c1 * s_2, s1 * c2; al = -2 * p1 * p2 / (p1 * p1 + p2 * p2); be = math.sqrt(max(0, 1 - al * al))
        g, u1, u2 = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, al, be])
        e = np.eye(3); V = np.zeros((9, 3))             # output (00,t,11) x environment
        V[:, 0] = np.kron(c1 * e[0], c2 * g + s_2 * u1) + np.kron(s1 * e[2], s_2 * g - c2 * u1)
        V[:, 2] = np.kron(c2 * e[2], c1 * g - s1 * u2) + np.kron(s_2 * e[0], s1 * g + c1 * u2)
        V[:, 1] = np.kron(e[1], g)
        err = max(err, abs(V.T @ V - np.eye(3)).max())
        L = [V.reshape(3, 3, 3)[:, k, :] for k in range(3)]
        K = [np.diag([c1, c2]), np.array([[0, s_2], [s1, 0]])]
        X = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        err = max(err, abs(sum(l @ C(X) @ l.T for l in L) - C(sum(k @ X @ k.T for k in K))).max())
    report("App. F / Proposition 5.1: the lift is an isometry and intertwines", err < 1e-12, f"max error {err:.1e}")


# ---------------------------------------------------------------- PART C: exact certificate for five times
def affine_parts():
    """Y = Y0 + l1 Y1 + l2 Y2 + l3 Y3 + t Y4: the five-time operator with channel 2 = E, others identity."""
    s = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    Js = [np.kron(s[0], s[0]) / 2] + [np.kron(s[i], s[i]) / 2 for i in (1, 2, 3)] + [np.kron(s[0], s[3]) / 2]
    out = []
    for Jm in Js:
        R = np.eye(2) / 2
        for k, J in enumerate([swap(2), Jm, swap(2), swap(2)]):
            A = np.kron(R, np.eye(2)); B = np.kron(np.eye(2 ** k), J); R = (A @ B + B @ A) / 2
        assert abs(np.imag(R)).max() == 0
        M = np.real(R) * 2 ** 12
        assert (M == np.round(M)).all()                  # dyadic entries, so exact in floating point
        out.append(M.astype(object).astype(int).astype(object))
    return out


def positive_definite(M):
    """Exact test for an integer symmetric matrix: all leading minors positive (Bareiss elimination)."""
    A = [[int(v) for v in r] for r in M]; n = len(A); prev = 1
    for k in range(n):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j], rest = divmod(A[i][j] * A[k][k] - A[i][k] * A[k][j], prev)
                assert rest == 0                         # the divisions in Bareiss elimination are exact
        prev = A[k][k]
    return True


PARTS = None
DEN = 2 ** 20                                             # denominators of the four parameters
SCALE = DEN * 2 ** 12
BLOCKS = [[i for i in range(32) if bin(i).count("1") % 2 == p] for p in (0, 1)]
EVALS = 0


def certified(l1, l2, l3, t):
    """True if sup over channels E1 of ||(E1^* x id) Y||_1 < 15/2 is proved exactly at this point."""
    global EVALS
    EVALS += 1
    c = []
    for v in (l1, l2, l3, t):
        w = Fr(v) * DEN
        assert w.denominator == 1
        c.append(int(w))
    Y = PARTS[0] * DEN + PARTS[1] * c[0] + PARTS[2] * c[1] + PARTS[3] * c[2] + PARTS[4] * c[3]
    assert all(Y[i, j] == 0 for i in BLOCKS[0] for j in BLOCKS[1])
    PP = np.zeros((32, 32), dtype=object)
    for b in BLOCKS:
        y = Y[np.ix_(b, b)]
        w, v = np.linalg.eigh((y / SCALE).astype(float))
        p = np.round(((v * np.maximum(w, 0)) @ v.T) * SCALE); p = (p + p.T) / 2
        p = np.array([[int(round(q)) for q in r] for r in p], dtype=object)
        p = (p + p.T) // 2
        for i in range(len(b)):
            p[i, i] += SCALE // 2 ** 20                   # small shift makes both parts strictly positive
        if not (positive_definite(p) and positive_definite(p - y)):
            return False
        PP[np.ix_(b, b)] = p
    A = 2 * PP - Y                                        # A = P + Q with P - Q = Y, P, Q > 0
    G = [[sum(A[i * 16 + k, j * 16 + k] for k in range(16)) for j in range(2)] for i in range(2)]
    M = [[4 * -G[i][j] + (15 * SCALE if i == j else 0) for j in range(2)] for i in range(2)]
    return positive_definite(M)                           # 2 * lambda_max(G) < 15/2


def part_C():
    global PARTS
    print("\nPART C: exact certificate for App. H / Lemma 5.4 (five times)")
    PARTS = affine_parts()
    h = Fr(1, 8)

    def tau_up(a, b):                                     # rational upper bound of sqrt((1-l1^2)(1-l2^2))
        v = (1 - (1 - a) ** 2) * (1 - (1 - b) ** 2)
        q = math.isqrt((v * DEN * DEN).numerator // (v * DEN * DEN).denominator) + 1
        return Fr(min(q, DEN), DEN) if v < 1 else Fr(1)

    stack = [(i * h, (i + 1) * h, j * h, (j + 1) * h) for i in range(8) for j in range(8) if (i, j) != (0, 0)]
    cells = 0; ok = True
    while stack:
        a1, a2, b1, b2 = stack.pop(); t = tau_up(a2, b2)
        if all(certified(1 - a, 1 - b, (1 - a) * (1 - b), t) for a in (a1, a2) for b in (b1, b2)):
            cells += 1
        elif a2 - a1 < Fr(1, 100):
            ok = False; break
        else:
            am, bm = (a1 + a2) / 2, (b1 + b2) / 2
            stack += [(a1, am, b1, bm), (a1, am, bm, b2), (am, a2, b1, bm), (am, a2, bm, b2)]
    report("cells away from the identity", ok, f"{cells} cells")
    near = all(certified(1 + h * u, 1 + h * w, 1 + h * (-(1 + k) + e), 2 * h)
               for k in (0, 1) for e in (Fr(0), h) for u, w in ((-1, -k), (-k, -1)))
    report("points near the identity", near, "8 points")
    print(f"     {EVALS} exact certificates checked")


# ---------------------------------------------------------------- growth table
def big_P(n, d):
    """P_n(d) from weight sectors."""
    total = 0.0
    for comp in itertools.combinations_with_replacement(range(n + 1), d):
        if sum(comp) != n:
            continue
        words = []
        def rec(w, left):
            if len(w) == n:
                words.append(tuple(w)); return
            for i in range(d):
                if left[i]:
                    left[i] -= 1; w.append(i); rec(w, left); w.pop(); left[i] += 1
        rec([], list(comp))
        pos = {w: i for i, w in enumerate(words)}
        N = len(words); x = np.eye(N)
        for m in range(n - 1):
            perm = np.array([pos[w[:m] + (w[m + 1], w[m]) + w[m + 2:]] for w in words])
            x = x[perm] if m == 0 else (x[:, perm] + x[perm]) / 2
        mult = math.factorial(d)
        for v in set(comp):
            mult //= math.factorial(comp.count(v))
        total += mult * np.abs(np.linalg.eigvalsh(x)).sum()
    return total / d


def part_growth():
    print("\nGrowth rates (Table 2)")
    vals = {n: big_P(n, 2) for n in range(2, 15)}
    print("     d=2 lower bound from n=14:", round(vals[14] ** (1 / 14), 5), "ratios n=9..13:",
          [round(vals[n + 1] / vals[n], 5) for n in range(9, 14)])
    for d in (3, 4):
        print(f"     d={d} lower bound from n=9:", round(big_P(9, d) ** (1 / 9), 5), f"({time.time()-T0:.0f}s)", flush=True)
    for d in (2, 3, 4):
        print(f"     d={d} upper bound:", round(math.sqrt(d / 4 * (d + math.sqrt(d * d + 8))), 5))


# ---------------------------------------------------------------- searches
def part_search():
    from scipy.optimize import minimize
    print("\nNumerical searches for counterexamples (no proof value)")

    def unpack(v, d, k):
        m = k * d * d
        Q, _ = np.linalg.qr((v[:m] + 1j * v[m:2 * m]).reshape(k * d, d))
        return [Q[i * d:(i + 1) * d] for i in range(k)]

    def search(f, size, starts, it):
        return max(-minimize(lambda v: -f(v), rng.normal(size=size), method="L-BFGS-B", options=dict(maxiter=it)).fun for _ in range(starts))

    def first(Y, d):                                       # d * lambda_max of the first marginal of |Y|
        w, v = np.linalg.eigh(Y); A = (v * abs(w)) @ v.conj().T; D = A.shape[0] // d
        return d * np.linalg.eigvalsh(np.einsum("iaja->ij", A.reshape(d, D, d, D)))[-1]

    for d, n, k, inputs, starts in [(2, 4, 2, 4, 10), (3, 3, 3, 4, 8)]:
        ex = -9
        for s in range(inputs):
            rho = np.diag(np.eye(d)[0]) if s == 0 else np.diag(rng.dirichlet(np.ones(d)))
            U = norm1(pdm(rho, [identity(d)] * (n - 1)))
            ex = max(ex, search(lambda v: norm1(pdm(rho, [unpack(v, d, k)] + [identity(d)] * (n - 2))), 2 * k * d * d, starts, 150) - U)
        print(f"     d={d}, n={n}, {inputs} inputs x {starts} starts, channel 1 free: largest excess {ex:.1e}", flush=True)
    for d, n, k, free, starts in [(3, 4, 3, 1, 10), (2, 6, 2, 2, 10)]:
        sz = 2 * k * d * d
        f = lambda v: first(pdm(np.eye(d) / d, [identity(d)] + [unpack(v[i * sz:(i + 1) * sz], d, k) for i in range(free)] + [identity(d)] * (n - 2 - free)), d)
        print(f"     d={d}, n={n}, maximally mixed, {starts} starts, channel 1 and {free} more free: largest excess {search(f, free * sz, starts, 100) - P(n, d):.1e}", flush=True)

    def memory(v, rho, n=3, dE=2):
        D = 2 * dE; sz = 2 * D * D; om = np.zeros((dE, dE)); om[0, 0] = 1
        R = pdm(np.kron(rho, om), [unpack(v[i * sz:(i + 1) * sz], D, 1) for i in range(n - 1)])
        T = R.reshape([2, dE] * n * 2)
        for k in range(n - 1, -1, -1):
            T = np.trace(T, axis1=2 * k + 1, axis2=2 * k + 1 + T.ndim // 2)
        return norm1(T.reshape(2 ** n, 2 ** n))
    for name, rho in [("maximally mixed", np.eye(2) / 2), ("pure", np.diag([1.0, 0.0]))]:
        ex = search(lambda v: memory(v, rho), 64, 10, 120) - norm1(pdm(rho, [identity(2)] * 2))
        print(f"     qubit with a one-qubit memory, n=3, {name} input, 10 starts: largest excess {ex:.1e}", flush=True)


if __name__ == "__main__":
    part_A(); part_dephasing(); part_B(); part_C()
    if "--growth" in sys.argv:
        part_growth()
    if "--search" in sys.argv:
        part_search()
    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}   ({time.time()-T0:.0f} s)")
    sys.exit(bool(FAILED))
