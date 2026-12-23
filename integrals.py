from molecule import System, Nucleus
import numpy as np
import math
import scipy.special
from scipy.special import comb

HeHH = System(
    nuclei=[Nucleus("He", position=[0, 0, 0]), Nucleus("Be", position=[1.4632, 0, 0])],
    electrons=2,
    xyz=False,
)

system = HeHH
alphas = np.array([base.alpha for nuc in system.nuclei for base in nuc.basis])  # (n,3)
reverse_mapping = np.array(
    [
        [f"{nuc.element}{i} {base.orbital}"]
        for i, nuc in enumerate(system.nuclei)
        for base in nuc.basis
    ]
)


def intis(system):

    def pad(x, n, fill):
        return np.concatenate([x, np.full(n - len(x), fill)])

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
    )  # (K,C,K,C) -> (K,K,C,C)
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
    f = XPA**la * XPB**lb + la * lb / (2 * p5)
    Sb = (np.pi / sum_alpha) ** (3 / 2) * np.exp(
        -mul_alpha / sum_alpha * dist_expanded**2
    )
    Sbf = Sb.reshape(K, K, C, C, 1) * np.prod(f, axis=-1)[..., None]

    S = np.sum(mul_w * (Sbf[..., 0]), axis=(2, 3))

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

    def kinetic_1d(i, j, XPA, XPB, p, b):
        return (
            j * (j - 1) * overlap_1d(i, j - 2, XPA, XPB, p)
            - 2 * b * (2 * j + 1) * overlap_1d(i, j, XPA, XPB, p)
            + 4 * b**2 * overlap_1d(i, j + 2, XPA, XPB, p)
        )

    # kinetic part

    Kab = np.exp(-mul_alpha / sum_alpha * dist_expanded**2)

    s1d = overlap_1d(la, lb, XPA, XPB, p5)
    d1d = kinetic_1d(la, lb, XPA, XPB, p5, b)

    sx, sy, sz = s1d[..., 0], s1d[..., 1], s1d[..., 2]
    dx, dy, dz = d1d[..., 0], d1d[..., 1], d1d[..., 2]

    T_prim = -0.5 * Kab * (dx * sy * sz + sx * dy * sz + sx * sy * dz)
    T = np.sum(mul_w * T_prim, axis=(2, 3))

    center_gauss = (
        alphas[:, None, :, None, None] * centers[:, None, None, None, :]
        + alphas[None, :, None, :, None] * centers[None, :, None, None, :]
    ) / (alphas[:, None, :, None, None] + alphas[None, :, None, :, None])

    t = sum_alpha[..., None] * np.sum(
        (center_gauss[:, :, :, :, None, :] - centers_nuc[None, None, None, None, :, :])
        ** 2,
        axis=-1,
    )

    # limit for the error function is 1
    def fo(t):
        Fo = np.ones_like(t)

        mask_t = t > 1e-10

        Fo[mask_t] = (
            1 / 2 * np.sqrt(np.pi / (t[mask_t])) * scipy.special.erf(np.sqrt(t[mask_t]))
        )
        return Fo

    Vne = -np.sum(
        mul_w[..., None]
        * (2 * np.pi / sum_alpha[..., None])
        * charges[None, None, None, None, :]
        * np.exp(
            -mul_alpha[..., None] / sum_alpha[..., None] * dist_expanded[..., None] ** 2
        )
        * fo(t),
        axis=(2, 3, -1),
    )

    # 2 electron integrals 11/22, 12/22, 11/12, 12/12 22/11, 22/12
    # 8 axes
    # axes: (mu, nu, p, q, lambda, sigma, r, s, xyz)
    #
    mul_w_expanded1 = mul_w[None, None, None, None, ...]  # (1,1,1,1,K,K,3,3)
    mul_w_expanded2 = mul_w[..., None, None, None, None]  # (K,K,3,3,1,1,1,1)
    mul_w_expanded_mul = mul_w_expanded1 * mul_w_expanded2  # (K,K,3,3,K,K,3,3)

    sum_alpha_1 = sum_alpha[..., None, None, None, None]
    sum_alpha_2 = sum_alpha[None, None, None, None, ...]

    mul_alpha_1 = mul_alpha[..., None, None, None, None]
    mul_alpha_2 = mul_alpha[None, None, None, None, ...]

    kab = np.exp(
        -mul_alpha_1 / sum_alpha_1 * dist_expanded[..., None, None, None, None] ** 2
    )
    kcd = np.exp(
        -mul_alpha_2 / sum_alpha_2 * dist_expanded[None, None, None, None, ...] ** 2
    )
    # double electron integral
    d = np.sum(
        mul_w_expanded_mul
        * 2
        * np.pi**2.5
        / (sum_alpha_1 * sum_alpha_2 * np.sqrt(sum_alpha_1 + sum_alpha_2))
        * kab
        * kcd
        * fo(
            sum_alpha_1
            * sum_alpha_2
            / (sum_alpha_1 + sum_alpha_2)
            * np.sum(
                (
                    center_gauss[:, :, :, :, None, None, None, None, :]
                    - center_gauss[None, None, None, None, :, :, :, :, :]
                )
                ** 2,
                axis=-1,
            )
        ),
        axis=(2, 3, 6, 7),
    )
    dist_nuc_center = np.linalg.norm(
        centers_nuc[:, None, :] - centers_nuc[None, :, :], axis=-1
    )
    s, U = np.linalg.eigh(S)
    X = U @ np.diag(s**-0.5) @ U.T
    P = np.zeros_like(S)
    charg_ab = charges[:, None] * charges[None, :]  # all charges (n,n)
    Vnn = np.zeros_like(dist_nuc_center)
    mask_v = dist_nuc_center != 0

    Vnn[mask_v] = charg_ab[mask_v] / dist_nuc_center[mask_v]
    Vnne = np.sum(np.tril(Vnn))  # pretty elegant but useless haha

    return Vnne, d, S, T, Vne, X, P
