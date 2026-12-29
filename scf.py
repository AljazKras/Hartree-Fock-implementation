import numpy as np
from pyscf import gto
from integrals import *
from grid import molecular_grid
from dft import eval_ao, xc


def diis(Fs, errors):
    n = len(Fs)
    B = -np.ones((n + 1, n + 1))
    B[n, n] = 0
    B[:n, :n] = [[np.sum(a * b) for b in errors] for a in errors]
    scale = np.max(np.diag(B)[:n])
    if scale < 1e-24:
        return Fs[-1]
    B[:n, :n] /= scale
    rhs = np.zeros(n + 1)
    rhs[n] = -1
    c = np.linalg.lstsq(B, rhs, rcond=None)[0][:n]
    return sum(ci * Fi for ci, Fi in zip(c, Fs))


def SCF(mol, max_iter=1000, method="hf", mix=1.0, tol_P=1e-6, tol_E=1e-8,
        n_r=100, n_theta=40, n_phi=20, R=20, return_P=False):

    if method not in ("hf", "dft"):
        raise ValueError(f"Unknown method: {method}")

    if isinstance(mol, gto.Mole):
        S = mol.intor("int1e_ovlp")
        T = mol.intor("int1e_kin")
        Vne = mol.intor("int1e_nuc")
        ERI = mol.intor("int2e")
        Vnn = mol.energy_nuc()
        n_occ = mol.nelectron // 2
    else:
        Vnn, ERI, S, T, Vne, _, _ = intis(mol)
        n_occ = mol.electrons // 2

    H = T + Vne
    s, U = np.linalg.eigh(S)
    X = U @ np.diag(s ** -0.5) @ U.T

    if method == "dft":
        pts, w = molecular_grid(mol, n_r, n_theta, n_phi, R)
        ao = eval_ao(mol, pts)

    P = np.zeros_like(S)
    E_old = 0.0
    E = []
    Fs, errors = [], []
    for it in range(max_iter):
        J = np.einsum("uvls,ls->uv", ERI, P)

        if method == "hf":
            V = -0.5 * np.einsum("ulvs,ls->uv", ERI, P)
            E_x = 0.5 * np.sum(P * V)
        else:
            E_x, V = xc(P, ao, w)

        F = H + J + V
        E_el = np.sum(P * H) + 0.5 * np.sum(P * J) + E_x
        E.append(E_el + Vnn)

        if it > 0:
            Fs = (Fs + [F])[-8:]
            errors = (errors + [X.T @ (F @ P @ S - S @ P @ F) @ X])[-8:]
            F = diis(Fs, errors)

        eps, C_prime = np.linalg.eigh(X.T @ F @ X)
        C = X @ C_prime
        C_occ = C[:, :n_occ]
        P_new = 2 * C_occ @ C_occ.T

        if np.max(np.abs(P_new - P)) < tol_P and abs(E_el - E_old) < tol_E:
            break

        P = P_new if it == 0 else mix * P_new + (1 - mix) * P
        E_old = E_el
    else:
        print(f"WARNING: {method} SCF not converged in {max_iter} iterations")

    E_tot = E_el + Vnn
    if return_P:
        return E_tot, P
    if isinstance(mol, gto.Mole):
        return E_tot
    return E_tot, E, C, eps, P


def KS(mol, max_iter=200, mix=1.0, tol_P=1e-8, tol_E=1e-10, **kwargs):
    return SCF(mol, max_iter, "dft", mix, tol_P, tol_E, **kwargs)
