#!/usr/bin/env python3
"""Checks for the paper "One quantum evolution for inhomogeneous universes".

Exact checks use fractions. Numerical tests use floating point numbers or random points and are tests, not proofs.
Lines that begin with "control" are statements that are false; the program must reject them.
The operator parts of the proofs are not checked here.
"""
from fractions import Fraction as Fr
from itertools import product
import random
import sys
import numpy as np

random.seed(7)
rng = np.random.default_rng(7)
ok = True


def report(name, good, info=""):
    global ok
    ok = ok and bool(good)
    print(("ok      " if good else "FAILED  ") + name + ("   " + info if info else ""))


def rf(a=-9, b=9, d=7):
    """random fraction"""
    return Fr(random.randint(a * d, b * d), d)


# ------------------------------------------------------------------ 1. kinetic form of the Gowdy variables, exact
def kinetic(shift):
    """p_S p_xi - p_P^2/2 against the form in x_1, x_2, x_3, with S=x1+x2, P=x1-x2, xi=2 x3+shift*S"""
    for _ in range(50):
        ps, pp, px = rf(), rf(), rf()
        p1, p2, p3 = ps + pp + shift * px, ps - pp + shift * px, 2 * px
        left = Fr(1, 8) * (p1 + p2 + p3) ** 2 - Fr(1, 4) * (p1 ** 2 + p2 ** 2 + p3 ** 2)
        if left != ps * px - Fr(1, 2) * pp ** 2:
            return False
    return True


report("1  kinetic form in S, xi, P (exact)", kinetic(Fr(1, 2)))
report("control: without the term S/2 in xi the kinetic form is different", not kinetic(Fr(0)))


# ------------------------------------------------------------------ 2. curvature, finite differences
def diff(f, z, h=2e-3):
    return (8 * (f(z + h) - f(z - h)) - (f(z + 2 * h) - f(z - 2 * h))) / (12 * h)


S = lambda z: 0.4 * np.sin(z) + 0.3 * z * z
P = lambda z: 0.7 * np.cos(1.3 * z)
Q = lambda z: 0.5 * np.sin(2 * z) + 0.2 * z
X3 = lambda z: 0.3 * z + 0.2 * np.cos(z)


def metric(z):
    s, p, q = S(z), P(z), Q(z)
    a = np.exp(s + p)
    return np.array([[np.exp(2 * X3(z)), 0, 0], [0, a, a * q], [0, a * q, a * q * q + np.exp(s - p)]])


def christoffel(z):
    dg = np.zeros((3, 3, 3))
    dg[0] = diff(metric, z)
    low = np.array([[[0.5 * (dg[k][l][j] + dg[j][l][k] - dg[l][j][k]) for k in range(3)] for j in range(3)] for l in range(3)])
    return np.einsum("il,ljk->ijk", np.linalg.inv(metric(z)), low)


def minus_gR(z):
    G = christoffel(z)
    dG = np.zeros((3, 3, 3, 3))
    dG[0] = diff(christoffel, z)
    ric = np.einsum("iijk->jk", dG) - np.einsum("kiji->jk", dG) + np.einsum("iil,ljk->jk", G, G) - np.einsum("ikl,lji->jk", G, G)
    return -np.linalg.det(metric(z)) * np.einsum("jk,jk", np.linalg.inv(metric(z)), ric)


def formula(z, c):
    s1, p1, q1, x1 = diff(S, z), diff(P, z), diff(Q, z), diff(X3, z)
    s2 = diff(lambda t: diff(S, t), z)
    return np.exp(2 * S(z)) * (2 * s2 - 2 * x1 * s1 + c * s1 ** 2 + 0.5 * (p1 ** 2 + np.exp(2 * P(z)) * q1 ** 2))


err = max(abs(minus_gR(z) - formula(z, 1.5)) for z in (0.6, 1.1, -0.7))
bad = min(abs(minus_gR(z) - formula(z, 1.0)) for z in (0.6, 1.1, -0.7))
report("2  curvature of the Gowdy metric (numerical)", err < 1e-6, f"largest error {err:.1e}")
report("control: coefficient 1 instead of 3/2 is rejected", bad > 1e-3, f"smallest error {bad:.1e}")


# ------------------------------------------------------------------ 3. the change of variables of Section 5, exact
# Polynomials in y=e^{S/2} (also negative powers) and one more variable; i*eta is replaced by a rational number kap.
def padd(*ts):
    out = {}
    for c, t in ts:
        for k, v in t.items():
            out[k] = out.get(k, 0) + c * v
    return {k: v for k, v in out.items() if v != 0}


def pmul(t, a, b, c=1):
    return {(i + a, j + b): c * v for (i, j), v in t.items()}


def d2(t):
    return {(i, j - 1): j * v for (i, j), v in t.items() if j}


def dS(t):
    return {(i, j): Fr(i, 2) * v for (i, j), v in t.items() if i}


def change(kap, k2, quarter):
    """apply (eta p_S - p^2/2 - e^{2S} k^2 q^2/2) to e^{S/4} e^{kap q^2/4} Phi(S, e^{S/2} q) and compare with the new operator on Phi"""
    phi = {(i, j): rf() for i in range(-2, 3) for j in range(0, 5)}
    g = {}
    for (i, j), v in phi.items():
        g[(i + j, j)] = g.get((i + j, j), 0) + v
    D = lambda t: padd((1, d2(t)), (1, pmul(t, 0, 1, kap / 2)))
    left = padd((-kap, dS(g)), (-kap * quarter, g), (Fr(1, 2), D(D(g))), (-Fr(1, 2) * k2, pmul(g, 4, 2)))
    new = padd((-kap, dS(phi)), (Fr(1, 2), pmul(d2(d2(phi)), 2, 0)), (-Fr(1, 2) * k2, pmul(phi, 2, 2)), (kap ** 2 / 8, pmul(phi, -2, 2)))
    right = {}
    for (i, j), v in new.items():
        right[(i + j, j)] = right.get((i + j, j), 0) + v
    return padd((1, left), (-1, right)) == {}


report("3  change of variables, one mode (exact)", all(change(rf(1, 5), Fr(random.randint(1, 9)) ** 2, Fr(1, 4)) for _ in range(20)))
report("control: without the factor e^{S/4} the identity fails", not change(Fr(3, 2), Fr(4), Fr(0)))

# ------------------------------------------------------------------ 4. the interaction V
n = 260
a = np.diag(np.sqrt(np.arange(1, n)), 1)
worst = 0.0
for lam, mu in ((1.0, 0.2), (0.5, 0.25), (2.0, 1.5), (3.0, 0.05)):
    h = lam * a.T @ a + mu * (a + a.T) @ (a + a.T)
    e0 = np.linalg.eigvalsh(h[: n - 5, : n - 5])[0]
    worst = max(worst, abs(e0 - (0.5 * np.sqrt(lam ** 2 + 4 * lam * mu) - 0.5 * lam)))
report("4a lowest value of one oscillator (numerical)", worst < 1e-9, f"largest error {worst:.1e}")
good = True
for _ in range(500):  # sqrt(1+x) >= 1+x/2-x^2/8 with x=4 mu/lambda, exact comparison of squares
    lam, mu = abs(rf()) + Fr(1, 7), abs(rf()) + Fr(1, 7)
    low = lam + 2 * (mu - mu ** 2 / lam)
    good = good and (low <= 0 or low ** 2 <= lam ** 2 + 4 * lam * mu)
report("4b lower bound mu - mu^2/lambda (exact at random points)", good)
low_wrong = lambda lam, mu: lam + 2 * (mu - mu ** 2 / (4 * lam))
report("control: the bound mu - mu^2/(4 lambda) is false", low_wrong(Fr(1), Fr(1)) ** 2 > 1 + 4)

ks, cut = (1, 1, 2, 3), 7  # four modes, up to 6 particles in each
occ = list(product(range(cut), repeat=len(ks)))
index = {o: i for i, o in enumerate(occ)}
g = np.array([1 / (2 * k) for k in ks])
num = np.array([sum(o) for o in occ], float)
inner = np.array([max(o) <= cut - 3 for o in occ])
ratio = 0.0
for _ in range(60):
    u = rng.normal(size=len(occ)) * inner * np.exp(-rng.uniform(0, 2) * num)
    b1, b2 = np.zeros_like(u), np.zeros_like(u)
    for o, i in index.items():
        if u[i] == 0:
            continue
        for j in range(len(ks)):
            up = list(o); up[j] += 2
            b2[index[tuple(up)]] += g[j] * np.sqrt((o[j] + 1) * (o[j] + 2)) * u[i]
            if o[j] >= 2:
                dn = list(o); dn[j] -= 2
                b1[index[tuple(dn)]] += g[j] * np.sqrt(o[j] * (o[j] - 1)) * u[i]
    nn = np.linalg.norm(g)
    ratio = max(ratio, np.linalg.norm(b1) / (nn * np.linalg.norm(num * u)), np.linalg.norm(b2) / (nn * np.linalg.norm((num + 2) * u)))
report("4c bounds for B and B* at random vectors (numerical)", ratio <= 1 + 1e-12, f"largest ratio {ratio:.3f}")
s = [sum(1.0 / k ** 2 for k in range(1, m + 1)) for m in (1000, 2000)]
t = [sum(float(k) ** 2 for k in range(1, m + 1)) for m in (1000, 2000)]
report("4d pair coefficients of V are square summable", s[1] - s[0] < 1e-3, f"tail {s[1]-s[0]:.1e}")
report("control: in the variables without rescaling (coefficients of order k) they are not", t[1] - t[0] > 1e3)


# ------------------------------------------------------------------ 5. the motion on the three-sphere, exact
def sphere_identities(sign):
    for _ in range(60):
        m = 3
        r, Pi = abs(rf()) + 1, rf(-3, 3)
        while r * r <= Pi * Pi:
            r += 1
        kap = r * r - Pi * Pi
        K = [rf(-3, 3) for _ in range(m)]
        h = [rf(-3, 3) for _ in range(m)]
        w2 = [abs(rf(0, 4)) + Fr(1, 7) for _ in range(m)]
        rho2 = sum(w * x * x for w, x in zip(w2, h))
        K2 = sum(x * x for x in K)
        E = r * r - K2 - rho2
        hK = sum(x * y for x, y in zip(h, K))
        # equations of motion divided by e
        dPi = 4 * (rho2 - sign * kap) - 4 * Pi * Pi
        dh = [-2 * x for x in K]
        dK = [2 * w * x - 4 * Pi * y for w, x, y in zip(w2, h, K)]
        dr = Pi * dPi / r
        dphi = (sum(x * y for x, y in zip(dh, K)) + sum(x * y for x, y in zip(h, dK))) / r - hK * dr / r ** 2
        want = 2 * r - (4 * K2 + 4 * Pi * hK) / r + 4 * Pi * hK * K2 / r ** 3 + E * (-2 / r + 4 * Pi * hK / r ** 3)
        if dPi != -4 * (K2 + E) or dphi != want or 2 * r * dPi != -8 * r * (K2 + E):
            return False
        # contraction: derivative of log(1+p^2+kappa e^2)/2, with e=e^{2a} rational
        e = abs(rf()) + Fr(1, 7)
        p = Pi * e
        dp = 4 * e * e * (rho2 - kap)
        if p * dp + 4 * kap * e * e * p != 4 * p * e * e * rho2:
            return False
    return True


report("5a derivatives along the motion on the three-sphere (exact)", sphere_identities(1))
report("control: with the other sign of the curvature they fail", not sphere_identities(-1))

M, om, kap = 300000, np.array([1.0, 2.0, 5.0]), 0.5
Pi = np.sinh(rng.uniform(-6, 6, M))
r = np.sqrt(Pi ** 2 + kap)
u = rng.normal(size=(M, 6))
u[: M // 2, :3] *= 10 ** rng.uniform(-6, 0, (M // 2, 1))
u /= np.linalg.norm(u, axis=1)[:, None]
size = np.sqrt(rng.uniform(0.5, 2, M))
K = u[:, :3] * (r * size)[:, None]
hh = u[:, 3:] * (r * size)[:, None] / om
K2, hK = (K ** 2).sum(1), (K * hh).sum(1)


def step2(mu):
    return np.max((-8 * r * K2 - mu * (2 * r - (4 * K2 + 4 * Pi * hK) / r + 4 * Pi * hK * K2 / r ** 3)) / r)


report("5b Step 2 of the proof for mu=0.05 and mu=0.01 (random points)", step2(0.05) < 0 and step2(0.01) < 0, f"largest A0/r: {step2(0.05):.3f}, {step2(0.01):.3f}")
report("control: for mu=2 the inequality is false", step2(2.0) > 0, f"largest A0/r: {step2(2.0):.3f}")
report("control: without the function phi (mu=0) there is no negative upper bound", step2(0.0) > -1e-6)


# ------------------------------------------------------------------ 6. where uniqueness fails, exact
def b3(v, w):
    return Fr(1, 4) * sum(v) * sum(w) - Fr(1, 2) * sum(x * y for x, y in zip(v, w))


wave = [[Fr(1 - (i == j)) for j in range(3)] for i in range(3)]
good = all(b3(wave[i], wave[i]) == 0 for i in range(3))
for A in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
    l = [sum(wave[i][j] for i in A) for j in range(3)]
    good = good and len({b3(wave[i], l) for i in A}) == 1 and b3(l, l) > 0
report("6a torus: lightlike covectors, timelike sums for two and three axes (exact)", good)
report("control: for one axis the sum is not timelike", not b3(wave[0], wave[0]) > 0)
b2 = lambda v, w: v[0] * w[1] + v[1] * w[0] - v[2] * w[2]
sS, v = (Fr(1), Fr(0), Fr(0)), (Fr(-3, 2), Fr(1), Fr(1))
l = tuple(5 * x + y for x, y in zip(sS, v))
report("6b twist and wave (exact)", (b2(sS, sS), b2(sS, v), b2(v, v), b2(sS, l), b2(v, l), b2(l, l)) == (0, 1, -4, 1, 1, 6))
report("control: S+v does not satisfy the condition", b2(sS, tuple(x + y for x, y in zip(sS, v))) != b2(v, tuple(x + y for x, y in zip(sS, v))))
good = True
for _ in range(100):
    T, D, Vw, Vp, A1, mu = (rf() for _ in range(6))
    dW, dA = mu * Vw + mu * Vp / 2, T - D - Vw - Vp
    W = (T + D + Vw + Vp) / 2
    good = good and dW + mu / 2 * dA - mu * (W + mu / 2 * A1) == -mu * D - mu / 2 * Vp - mu ** 2 / 2 * A1
report("6c the identity for W and A_1 (exact)", good)

x = np.linspace(-9, 9, 60001)
f = (1 + 0.3j * x + 0.2 * x ** 2) * np.exp(-x ** 2 / 2)
bb = x * np.exp(-x ** 2 / 3)
U = 1.7 * x ** 2
dd = lambda y: np.gradient(y, x, edge_order=2)
quad = lambda y: float(np.sum(y) * (x[1] - x[0]))
Xf = bb * dd(f) + 0.5 * dd(bb) * f
left = quad(np.real(np.conj(dd(dd(f)) - U * f) * Xf))
part = [quad(0.5 * bb * dd(U) * abs(f) ** 2), -quad(dd(bb) * abs(dd(f)) ** 2), quad(0.25 * dd(dd(dd(bb))) * abs(f) ** 2)]
report("6d integration by parts for A_2 (numerical)", abs(left - sum(part)) < 1e-5, f"error {abs(left-sum(part)):.1e}")
report("control: without the last term it fails", abs(left - part[0] - part[1]) > 1e-3)

print("RESULT ALL CHECKS PASSED" if ok else "RESULT SOME CHECKS DID NOT PASS")
sys.exit(0 if ok else 1)
