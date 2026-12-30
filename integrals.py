from molecule import System, Nucleus
import numpy as np
import math
from functools import cache
import scipy.special
from scipy.special import comb


def boys(n_max, t):
    a = n_max + 0.5
    small = t < 1e-8
    t_safe = np.where(small, 1.0, t)
    top = 0.5 * scipy.special.gamma(a) * scipy.special.gammainc(a, t_safe) / t_safe**a
    F = [np.where(small, 1 / (2 * n_max + 1) - t / (2 * n_max + 3), top)]
    exp_t = np.exp(-t)
    for n in range(n_max - 1, -1, -1):
        F.insert(0, (2 * t * F[0] + exp_t) / (2 * n + 1))
    return F


TUV = [(t, u, v) for t in range(3) for u in range(3 - t) for v in range(3 - t - u)]


def hermite_coulomb(order, p, R):
    """Returns the function get(t, u, v) for the integrals R_tuv, t + u + v <= order."""
    X, Y, Z = np.moveaxis(R, -1, 0)
    F = boys(order, p * np.sum(R**2, axis=-1))

    @cache
    def get(t, u, v, n=0):
        if min(t, u, v) < 0:
            return 0
        if t > 0:
            return X * get(t - 1, u, v, n + 1) + (t - 1) * get(t - 2, u, v, n + 1)
        if u > 0:
            return Y * get(t, u - 1, v, n + 1) + (u - 1) * get(t, u - 2, v, n + 1)
        if v > 0:
            return Z * get(t, u, v - 1, n + 1) + (v - 1) * get(t, u, v - 2, n + 1)
        return (-2 * p) ** n * F[n]

    return get


def intis(system):

    def pad(x, n, fill):
        return np.concatenate([x, np.full(n - len(x), fill)])

    # translating into np arrays
    # first there can be more than one orbital per nucleus
    n_max = max(len(b.alpha) for nuc in system.nuclei for b in nuc.basis)
    alphas = np.array(
        [pad(b.alpha, n_max, 1.0) for nuc in system.nuclei for b in nuc.basis]
    )  # (K, C)
    N = np.array([pad(b.N, n_max, 0.0) for nuc in system.nuclei for b in nuc.basis])
    centers = np.array(
        [base.center for nuc in system.nuclei for base in nuc.basis]
    )  # (K,C) - (K,1)
    coefs = np.array(
        [pad(b.coef, n_max, 0.0) for nuc in system.nuclei for b in nuc.basis]
    )
    charges = np.array([nuc.charge for nuc in system.nuclei])
    centers_nuc = np.array([nuc.position for nuc in system.nuclei])
    lmn = np.array(
        [base.angular for nuc in system.nuclei for base in nuc.basis]
    )  # (K, 3)

    reverse_mapping = np.array(
        [
            [f"{nuc.element}{i} {base.orbital}"]
            for i, nuc in enumerate(system.nuclei)
            for base in nuc.basis
        ]
    )

    K = coefs.shape[0]  # num
    C = coefs.shape[1]

    # Sab per nucleus so it's nuc x nuc combinations
    w = N * coefs  # (K,C)
    # doesnt depend on angular momentum

    diff_vector = centers[:, None, :] - centers[None, :, :]  # (K,K,C) KxK combinations
    dist = np.linalg.norm(diff_vector, axis=-1)  # (n,n) KxK combinations
    sum_alpha = np.add.outer(alphas, alphas).transpose(
        0, 2, 1, 3
    )  # (K,C,K,C) -> (K,K,C,C) # all combinations
    mul_alpha = np.einsum("ab,cd->acbd", alphas, alphas)  # (K,K,C,C)
    mul_w = np.einsum("ab,cd->acbd", w, w)  # (K,K,C,C)
    dist_expanded = dist[:, :, None, None]
    p5 = sum_alpha.reshape(K, K, C, C, 1)

    a = alphas[:, None, :, None, None]  # (K, 1, C, 1, 1)
    b = alphas[None, :, None, :, None]  # (1, K, 1, C, 1)
    diff_vector_expanded = diff_vector.reshape(K, K, 1, 1, 3)  # (K,K,1,1,C)
    # (1,1),(0,1),(1,0),(0,0)

    XPA = -b / p5 * diff_vector_expanded  # (K,K,C,C,C)
    XPB = a / p5 * diff_vector_expanded
    la = lmn.reshape(K, 1, 1, 1, 3)
    lb = lmn.reshape(1, K, 1, 1, 3)

    f = XPA**la * XPB**lb + la * lb / (2 * p5)  # (K, K, C, C, 3)

    def moment(n, p):
        doublefactorial = {-1: 1, 0: 1, 1: 1, 3: 3, 5: 15}
        if n % 2 == 0:
            return doublefactorial[n - 1] / (2 * p) ** (n / 2) * np.sqrt(np.pi / p)
        else:
            return np.zeros_like(p, dtype=float)

    def overlap_1d(i, j, XPA, XPB, p, lmax=3):
        result = 0
        for r in range(lmax + 1):
            for s in range(lmax + 1):
                c = comb(i, r) * comb(j, s)
                ea = np.where(r <= i, i - r, 0)
                eb = np.where(s <= j, j - s, 0)
                result = result + c * XPA**ea * XPB**eb * moment(r + s, p)
        return result

    # https://arxiv.org/pdf/2007.12057
    def kinetic_1d(i, j, XPA, XPB, p, b):
        return (
            j * (j - 1) * overlap_1d(i, j - 2, XPA, XPB, p)
            - 2 * b * (2 * j + 1) * overlap_1d(i, j, XPA, XPB, p)
            + 4 * b**2 * overlap_1d(i, j + 2, XPA, XPB, p)
        )

    # distance between two gaussians
    Kab = np.exp(-mul_alpha / sum_alpha * dist_expanded**2)

    # 1d overlap
    s1d = overlap_1d(la, lb, XPA, XPB, p5)  # (K,K,C,C,3)
    # 1d kinetic
    d1d = kinetic_1d(la, lb, XPA, XPB, p5, b)

    S = np.sum(mul_w * Kab * np.prod(s1d, axis=-1), axis=(2, 3))

    # splitting by axis
    sx, sy, sz = s1d[..., 0], s1d[..., 1], s1d[..., 2]
    dx, dy, dz = d1d[..., 0], d1d[..., 1], d1d[..., 2]

    T_prim = -0.5 * Kab * (dx * sy * sz + sx * dy * sz + sx * sy * dz)
    # normalisation
    T = np.sum(mul_w * T_prim, axis=(2, 3))

    # center of the gaussians
    center_gauss = (
        alphas[:, None, :, None, None] * centers[:, None, None, None, :]
        + alphas[None, :, None, :, None] * centers[None, :, None, None, :]
    ) / (alphas[:, None, :, None, None] + alphas[None, :, None, :, None])

    # McMurchie–Davidson hermite coeficients
    E = [f, (la * XPB**lb + lb * XPA**la) / (2 * p5), la * lb / (4 * p5**2)]

    E_tuv = (
        mul_w
        * Kab
        * np.array([E[t][..., 0] * E[u][..., 1] * E[v][..., 2] for t, u, v in TUV])
    )

    R_nuc = hermite_coulomb(
        2, sum_alpha[..., None], center_gauss[..., None, :] - centers_nuc
    )
    potential = sum(e * (R_nuc(*tuv) @ charges) for e, tuv in zip(E_tuv, TUV))
    Vne = -np.sum(2 * np.pi / sum_alpha * potential, axis=(2, 3))

    row, col = np.triu_indices(K)
    n_pair = len(row)
    p_pair = sum_alpha[row, col].ravel()
    P_pair = center_gauss[row, col].reshape(-1, 3)
    E_pair = E_tuv[:, row, col].reshape(len(TUV), -1)

    p_sum = p_pair[:, None] + p_pair[None, :]
    p_mul = p_pair[:, None] * p_pair[None, :]
    R_ee = hermite_coulomb(4, p_mul / p_sum, P_pair[:, None, :] - P_pair[None, :, :])
    prefactor = 2 * np.pi**2.5 / (p_mul * np.sqrt(p_sum))

    pair_eri = np.zeros((n_pair, n_pair))
    for e_bra, (t, u, v) in zip(E_pair, TUV):
        inner = sum(
            (-1) ** (t2 + u2 + v2) * e_ket * R_ee(t + t2, u + u2, v + v2)
            for e_ket, (t2, u2, v2) in zip(E_pair, TUV)
        )
        term = e_bra[:, None] * prefactor * inner
        pair_eri += term.reshape(n_pair, C * C, n_pair, C * C).sum(axis=(1, 3))

    pair_index = np.zeros((K, K), dtype=int)
    pair_index[row, col] = np.arange(n_pair)
    pair_index[col, row] = np.arange(n_pair)
    d = pair_eri[pair_index[:, :, None, None], pair_index[None, None, :, :]]

    dist_nuc_center = np.linalg.norm(
        centers_nuc[:, None, :] - centers_nuc[None, :, :], axis=-1
    )

    s, U = np.linalg.eigh(S)
    X = U @ np.diag(s**-0.5) @ U.T
    P = np.zeros_like(S)
    charg_ab = charges[:, None] * charges[None, :]  # all charges (n,n)
    Vnn = np.zeros_like(dist_nuc_center)
    mask_v = dist_nuc_center != 0

    # nucleii repulsion
    Vnn[mask_v] = charg_ab[mask_v] / dist_nuc_center[mask_v]
    Vnne = np.sum(np.tril(Vnn))  # pretty elegant but useless haha

    # Vnne: nucleus-nucleus repulsion energy (scalar)
    # d:    two-electron integrals (uv|ls), (K,K,K,K)
    # S:    overlap matrix, (K,K)
    # T:    kinetic energy matrix, (K,K)
    # Vne:  nucleus-electron attraction matrix, (K,K)
    # X:    orthogonalization matrix S^(-1/2), (K,K)
    # P:    initial density matrix, all zeros, (K,K)

    return Vnne, d, S, T, Vne, X, P
