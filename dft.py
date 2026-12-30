import numpy as np
from pyscf import gto


# https://en.wikipedia.org/wiki/Local-density_approximation
def lda(rho):
    cx = (3 / np.pi) ** (1 / 3)
    rho = np.maximum(rho, 1e-14)
    rho13 = rho ** (1 / 3)
    e_x = -0.75 * cx * rho13
    v_x = -cx * rho13
    # energy, potential
    return e_x, v_x #energy per electron, potential per point

#rs https://en.wikipedia.org/wiki/Local-density_approximation
#Wigner correlation https://arxiv.org/pdf/physics/0604206
def lda_correlation(rho):

    rho = np.maximum(rho, 1e-14)
    rs = (3 / (4 * np.pi * rho)) ** (1 / 3)

    #wigner correlation
    e_c = -0.44 / (rs + 7.8)
    #derivate
    de_drs = 0.44 / (rs + 7.8) ** 2
    v_c = e_c - rs / 3 * de_drs #potential
    return e_c, v_c


def primitive_norm(alpha, l):
    N = (2 * alpha / np.pi) ** 0.75
    return N if l == 0 else N * np.sqrt(4 * alpha)


def basis_functions(mol):
    if not isinstance(mol, gto.Mole):
        return [
            (b.center, b.alpha, b.N * b.coef, b.angular)
            for nuc in mol.nuclei
            for b in nuc.basis
        ]

    angular = {0: [(0, 0, 0)], 1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)]}
    basis = []
    for shell in range(mol.nbas):
        l = mol.bas_angular(shell)
        if l not in angular:
            raise NotImplementedError("Only s and p orbitals are supported")
        center = mol.bas_coord(shell)
        alpha = mol.bas_exp(shell)
        for coef in mol.bas_ctr_coeff(shell).T:
            for lmn in angular[l]:
                basis.append((center, alpha, primitive_norm(alpha, l) * coef, lmn))
    return basis


def eval_ao(mol, pts):
    """
    value of each basis function in every point
    :param mol:
    :param pts:
    :return:
    """
    pts = np.asarray(pts, float)
    basis = basis_functions(mol)
    ao = np.empty((len(pts), len(basis)))
    for i, (center, alpha, c, lmn) in enumerate(basis):

        d = pts - center
        r2 = np.linalg.norm(d, axis=-1) ** 2
        radial = np.exp(-np.outer(r2, alpha)) @ c
        ao[:, i] = np.prod(d ** np.asarray(lmn), axis=1) * radial
    return ao  # (points, basis functions)


def xc(P, ao, w,corellation = False):
    # clipping
    rho = np.einsum("gu,gu->g", ao @ P, ao)
    e_x, v_x = lda(rho)
    e_xc, v_xc = lda_correlation(rho)
    if corellation:
        e_x,v_x = e_x +e_xc, v_x +v_xc
    Exc = np.sum(w * rho * e_x)
    Vxc = ao.T @ (ao * (w * v_x)[:, None])
    return Exc, Vxc,rho
