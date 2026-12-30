#!/usr/bin/env python3
"""Checks for the paper "One quantum evolution for inhomogeneous universes", version 2.0.
Parts 1 to 6 belong to the results of version 1.0. Parts 7 and 8 belong to the results on many cells, which are new in version 2.0.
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


# ------------------------------------------------------------------ 7. many cells, exact
def gram(ws, form):
    return [[form(v, w) for w in ws] for v in ws]


def no_positive_direction(A):
    """decides with fractions whether the symmetric matrix A has no positive eigenvalue (elimination for -A)"""
    B, m = [[-Fr(x) for x in row] for row in A], len(A)
    for k in range(m):
        if B[k][k] < 0 or (B[k][k] == 0 and any(B[k][i] != 0 for i in range(k + 1, m))):
            return False
        if B[k][k] > 0:
            for i in range(k + 1, m):
                q = B[i][k] / B[k][k]
                B[i] = [x - q * y for x, y in zip(B[i], B[k])]
    return True


def cells(v, w):
    """kinetic form of N cells, sum over the cells of a*a' - y*y'; coordinates (a_1,y_1,a_2,y_2,...)"""
    return sum(Fr((-1) ** i) * x * y for i, (x, y) in enumerate(zip(v, w)))


def chain(N, s):
    """covectors a_j + s*y_j + a_{j+1} - y_{j+1}, j=1..N-1"""
    out = []
    for j in range(N - 1):
        w = [Fr(0)] * (2 * N)
        w[2 * j: 2 * j + 4] = [Fr(1), Fr(s), Fr(1), Fr(-1)]
        out.append(w)
    return out


def combine(r, ws):
    return [sum(c * w[i] for c, w in zip(r, ws)) for i in range(len(ws[0]))]


# All products of different covectors are >= 0. Then "no nonnegative sum is timelike" is the same as "no positive eigenvalue".
verdict, signs = {}, True
for N in range(2, 7):
    G = gram(chain(N, 2), cells)
    signs = signs and all(G[i][j] == (-3 if i == j else 3 if abs(i - j) == 1 else 0) for i in range(N - 1) for j in range(N - 1))
    verdict[N] = no_positive_direction(G)
report("7a chain: the products are -3, 3, 0 for N=2,...,6 (exact)", signs)
report("7b chain: no sum is timelike exactly for N=2 and N=3 (exact)", verdict == {2: True, 3: True, 4: False, 5: False, 6: False})
W3 = chain(3, 2)
good = all(cells(combine((r, t), W3), combine((r, t), W3)) == -3 * (r - t) ** 2 for r, t in ((rf(), rf()) for _ in range(50)))
report("7c chain, N=3: the square of r1*w1+r2*w2 is -3(r1-r2)^2, and w1+w2 has the products 0 and 0 (exact)", good and [cells(combine((1, 1), W3), w) for w in W3] == [0, 0])


def condition(r, ws, form):
    """hypotheses of the theorem on several extensions: l timelike, all products >= 0, and > 0 where r_i > 0"""
    l = combine(r, ws)
    pr = [form(l, w) for w in ws]
    return form(l, l) > 0 and all(x >= 0 for x in pr) and all(x > 0 for x, c in zip(pr, r) if c > 0), pr, form(l, l)


good = True
for N in range(4, 7):
    yes, pr, sq = condition([2, 3, 2] + [0] * (N - 4), chain(N, 2), cells)
    good = good and yes and pr == [3, 3, 3, 6, 0][: N - 1] and sq == 21
report("7d chain, N=4,5,6: l=2w1+3w2+2w3 has the products 3,3,3,6,0 and the square 21 (exact)", good)
report("control: l=w1+w2+w3 is timelike but does not satisfy the condition", condition([1, 1, 1], chain(4, 2), cells)[2] > 0 and not condition([1, 1, 1], chain(4, 2), cells)[0])
report("control: for N=3 the sums 2w1+3w2 and w1+w2 do not satisfy the condition", not condition([2, 3], W3, cells)[0] and not condition([1, 1], W3, cells)[0])
report("7e with 3y_j instead of 2y_j no sum is timelike for N=2,...,6 (exact)", all(no_positive_direction(gram(chain(N, 3), cells)) for N in range(2, 7)))


def flat(d, c):
    return lambda v, w: Fr(1, 2) * (sum(v) * sum(w) * c - sum(x * y for x, y in zip(v, w)))


grad = lambda d: [[Fr(int(i != j)) for j in range(d)] for i in range(d)]
good = all(gram(grad(d), flat(d, Fr(1, d - 1))) == [[Fr(int(i != j), 2) for j in range(d)] for i in range(d)] for d in range(2, 9))
report("7f gradient terms: products 0 and 1/2 in dimension 2,...,8 (exact)", good)
report("control: with 1/d instead of 1/(d-1) the covectors are not lightlike", flat(3, Fr(1, 3))(grad(3)[0], grad(3)[0]) != 0)


def links(d, N, ls):
    """covectors w^(i)(x_j)+w^(i)(x_k) of links (i,j,k) between cells with their own metrics, and their products"""
    ws = []
    for i, j, k in ls:
        w = [Fr(0)] * (N * d)
        for c in (j, k):
            for a in range(d):
                w[c * d + a] = Fr(int(a != i))
        ws.append(w)
    f = flat(d, Fr(1, d - 1))
    return gram(ws, lambda v, w: sum(f(v[c * d: c * d + d], w[c * d: c * d + d]) for c in range(N)))


def equal_products(G):
    """l = sum of all covectors: equal positive products, and exactly one positive direction on the span, no null vector"""
    m, s = len(G), {sum(row) for row in G}
    t = G[0][1]
    return len(s) == 1 and min(s) > 0 and t > 0 and all(G[i][j] == (0 if i == j else t) for i in range(m) for j in range(m))


good = equal_products(links(3, 2, [(0, 0, 1), (1, 0, 1)])) and equal_products(links(3, 2, [(0, 0, 1), (1, 0, 1), (2, 0, 1)]))
good = good and equal_products(links(3, 3, [(0, 0, 1), (1, 1, 2)])) and equal_products(links(3, 4, [(0, 0, 1), (1, 0, 2), (2, 0, 3)]))
report("7g links in different directions, own volumes: equal products (exact)", good)
report("7h links in one direction, own volumes: all products are 0 (exact)", all(x == 0 for row in links(3, 4, [(0, 0, 1), (0, 1, 2), (0, 2, 3), (0, 3, 0)]) for x in row))
report("control: a square of four links in two directions does not have equal products for each pair", not equal_products(links(2, 4, [(0, 0, 1), (1, 1, 2), (0, 2, 3), (1, 3, 0)])))

# the simplex of the covectors and the condition on the number m of directions
good = True
for m in range(2, 10):
    t2 = Fr(m - 1, 2 * m)
    G = [[t2 if i == j else -Fr(1, 2 * m) for j in range(m)] for i in range(m)]
    good = good and all(sum(row) == 0 for row in G) and t2 - G[0][1] == Fr(1, 2)
    G2 = [[sum(G[i][k] * G[k][j] for k in range(m)) for j in range(m)] for i in range(m)]  # sum of u u^T is a multiple of 1
    good = good and G2 == [[m * t2 / (m - 1) * x for x in row] for row in G]
    good = good and (Fr(1, 2 * (m - 1)) > Fr(1, 16)) == (m <= 8)
report("7i the vectors u_i, and the condition m<=8 (exact)", good)


# ------------------------------------------------------------------ 8. operator identities, exact
# Polynomials in one variable t as lists; p=-i d/dt. Every identity is written without i.
def der(f, k=1):
    for _ in range(k):
        f = [i * c for i, c in enumerate(f)][1:] or [Fr(0)]
    return f


def mul(f, g):
    out = [Fr(0)] * (len(f) + len(g) - 1)
    for i, x in enumerate(f):
        for j, y in enumerate(g):
            out[i + j] += x * y
    return out


def lin(*terms):
    m = max(len(f) for _, f in terms)
    return [sum((Fr(c) * f[i] for c, f in terms if i < len(f)), Fr(0)) for i in range(m)]


is_zero = lambda f: all(c == 0 for c in f)


def identities(quarter):
    """returns the truth of the three identities in the proof of the theorem on several extensions, for random polynomials"""
    f, g = [rf(d=3) for _ in range(6)], [rf(d=2) for _ in range(4)]
    L2, t2, gg = rf(1, 4, 2) ** 2, rf(1, 4, 3) ** 2, mul(g, g)
    D = lambda u: lin((L2, u), (-t2, der(u, 2)))                                   # Lambda^2+theta^2 p^2
    E = lambda u: lin((1, der(mul(g, u))), (1, mul(g, der(u))))                    # p g + g p = -i E
    # (I) D(1/2{pg+gp, pR} - i/4 [g^2, pR])D with R=1/D
    one = lin((-Fr(1, 2), D(E(der(f)))), (-Fr(1, 2), der(E(D(f)))), (-Fr(1, 4), D(mul(gg, der(f)))), (Fr(1, 4), der(mul(gg, D(f)))))
    right = lin((-2 * L2, der(mul(g, der(f)))), (2 * t2, der(mul(g, der(f, 2)), 2)), (-L2 / 2, mul(der(g, 2), f)),
                (t2 / 2, der(mul(der(g, 2), der(f)))), (quarter * L2, mul(der(gg), f)), (quarter * t2, der(mul(der(gg), der(f)))))
    # (II) D{g, pR}D = L2 (g p+p g) + t2 p (g p+p g) p, both sides multiplied by i
    two = lin((1, D(mul(g, der(f)))), (1, der(mul(g, D(f)))), (-L2, E(f)), (t2, der(E(der(f)))))
    # (III) (p - i g/2)^2 = p^2 - i/2 (p g+g p) - g^2/4
    q = lambda u: lin((1, der(u)), (Fr(1, 2), mul(g, u)))
    three = lin((1, q(q(f))), (-1, der(f, 2)), (-Fr(1, 2), E(f)), (-Fr(1, 4), mul(gg, f)))
    # (IV) p V p = (V p^2+p^2 V)/2 + V''/2
    four = lin((-1, der(mul(g, der(f)))), (Fr(1, 2), mul(g, der(f, 2))), (Fr(1, 2), der(mul(g, f), 2)), (-Fr(1, 2), mul(der(g, 2), f)))
    # (V) r p^2 r = p r^2 p - r r''
    five = lin((-1, mul(g, der(mul(g, f), 2))), (1, der(mul(gg, der(f)))), (1, mul(mul(g, der(g, 2)), f)))
    return is_zero(lin((1, one), (-1, right))), is_zero(two), is_zero(three), is_zero(four), is_zero(five)


report("8a five operator identities at random polynomials (exact)", all(all(identities(Fr(1, 4))) for _ in range(20)))
report("control: with 1/2 instead of 1/4 the first identity is false", not any(identities(Fr(1, 2))[0] for _ in range(20)))
p0, La, al = rng.uniform(-20, 20, 4000), 2.0, rng.uniform(0, 1.9, 4000)
imag = np.imag(np.arctan((p0 + 1j * al) / La))
logs = 0.25 * np.log((p0 ** 2 + (La + al) ** 2) / (p0 ** 2 + (La - al) ** 2))
report("8b imaginary part of the arc tangent and its lower bound (random points)", np.max(abs(imag - logs)) < 1e-12 and np.min(logs - La * al / (p0 ** 2 + (La + al) ** 2)) > -1e-12)
report("control: the bound without the shift by alpha is false", np.min(logs - La * al / (p0 ** 2 + La ** 2 * 0.5)) < 0)


def two_variables(half):
    """approximate solutions in one variable z and one h: d/dt of l^(rho-j/2) G(xi,eta), l=e^{tau t/2}, for G=xi^a eta^b (exact)"""
    for _ in range(40):
        tau, a, b, j, m, n = rf(1, 3), random.randint(0, 5), random.randint(0, 5), random.randint(0, 3), random.randint(2, 8), random.randint(1, 5)
        rho = (Fr(m - 1, 2) + n - half) / 2
        left = tau / 2 * (rho - Fr(j, 2)) + tau / 4 * a + tau / 2 * b     # exact power of l, since xi ~ l^{1/2}, eta ~ l
        iA_xi, iA_eta = a + Fr(m - 1, 2), b + Fr(n, 2)                    # i A = x d/dx + dimension/2 on homogeneous functions
        if left != -Fr(j + 1, 4) * tau + tau / 4 * iA_xi + tau / 2 * iA_eta:
            return False
    return True


report("8c the power rho in the approximate solutions (exact)", two_variables(1))
report("control: with another power it fails", not two_variables(0))
good = True
for _ in range(100):  # the identities for Pi and J_k along the motion
    tau, pt, l = rf(1, 3), rf(1, 5), rf(1, 5)
    modes = [(rf(1, 5), rf(), rf(), rf()) for _ in range(3)]              # Omega, Omega', h, p
    e = [p * p + O * O * h * h for O, dO, h, p in modes]
    hp, dhp = sum(h * p for O, dO, h, p in modes), sum(2 * (O * O * h * h - p * p) for O, dO, h, p in modes)
    dpt, dl = 2 * tau * sum(O * O * h * h for O, dO, h, p in modes), tau * l * pt
    dPi = dpt / l - pt * dl / l ** 2
    left = dPi - tau / 2 * (dhp / l - hp * dl / l ** 2)
    good = good and left == tau ** 2 / 2 * (pt / l) * hp - tau / l * (pt ** 2 - sum(e))
    for (O, dO, h, p), ek in zip(modes, e):
        dJ = 2 * dO * h * h - ek * dO / O ** 2
        good = good and dJ == dO / O ** 2 / 2 * 2 * (O * O * h * h - p * p) and abs(h * p) <= ek / O / 2
report("8d the identities for Pi and J_k along the motion (exact)", good)

print("RESULT ALL CHECKS PASSED" if ok else "RESULT SOME CHECKS DID NOT PASS")
sys.exit(0 if ok else 1)
