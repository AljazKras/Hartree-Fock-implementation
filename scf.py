import numpy as np
from pyscf import gto
from integrals import *
from grid import molecular_grid
from dft import eval_ao, xc
from molecule import *

# counters over all SCF calls, reset with reset_scf_stats()
scf_stats = {"calls": 0, "failed": 0, "iterations": 0}
BASES = {"sto-3g": STO3G, "sto-6g": STO6G}


def reset_scf_stats():
    for key in scf_stats:
        scf_stats[key] = 0


def from_pyscf(mol, basis=STO6G):
    nuclei = [
        Nucleus(mol.atom_pure_symbol(i), position=mol.atom_coord(i), basis=basis)
        for i in range(mol.natm)
    ]
    return System(nuclei, charge=mol.charge)


def SCF(
    mol,
    max_iter=1000,
    method="HF",
    mix=1.0,
    tol_P=1e-6,
    tol_E=1e-8,
    n_r=100,
    n_theta=40,
    n_phi=20,
    R=20,
    return_P=False,
    previous_p=None,
):

    method = method.upper()
    if method not in ("HF", "DFT"):
        raise ValueError(f"Unknown method: {method}")

    scf_stats["calls"] += 1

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
    X = U @ np.diag(s**-0.5) @ U.T

    if method == "DFT":
        pts, w = molecular_grid(mol, n_r, n_theta, n_phi, R)
        ao = eval_ao(mol, pts)

    if previous_p is not None:
        P = previous_p
    else:
        P = np.zeros_like(S)

    E_old = 0.0

    E = []
    rho = None

    for it in range(max_iter):
        J = np.einsum("uvls,ls->uv", ERI, P)

        if method == "HF":
            V = -0.5 * np.einsum("ulvs,ls->uv", ERI, P)
            Ex = 0.5 * np.sum(P * V)
        else:
            Ex, V, rho = xc(P, ao, w)

        F = H + J + V
        E_el = np.sum(P * H) + 0.5 * np.sum(P * J) + Ex
        E.append(E_el + Vnn)

        eps, C_prime = np.linalg.eigh(X.T @ F @ X)
        C = X @ C_prime
        C_occ = C[:, :n_occ]
        P_new = 2 * C_occ @ C_occ.T

        if np.max(np.abs(P_new - P)) < tol_P and abs(E_el - E_old) < tol_E:
            break

        P = P_new if it == 0 else mix * P_new + (1 - mix) * P
        E_old = E_el
    else:
        scf_stats["failed"] += 1
        print(f"WARNING: {method} SCF not converged in {max_iter} iterations")

    scf_stats["iterations"] += it + 1

    E_tot = E_el + Vnn
    if return_P:
        return E_tot, P

    # K = number of basis functions, energies in hartree
    # E_tot: total energy (electrons + nuclear repulsion)
    # E:     list of total energies, one per iteration
    # C:     (K, K) orbital coefficients, column i is the i-th molecular orbital
    # eps:   (K,) orbital energies, ascending; the first n_occ are occupied
    # P:     (K, K) density matrix
    # rho:   (G,) density in the grid points, None for HF
    return E_tot, E, C, eps, P, rho


def KS(mol, max_iter=200, mix=0.5, tol_P=1e-8, tol_E=1e-10, **kwargs):
    return SCF(mol, max_iter, "dft", mix, tol_P, tol_E, **kwargs)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from systems import systems

    mol = systems(10)
    E_tot, E, C, eps, P, rho = SCF(from_pyscf(mol, STO6G), max_iter=1000, return_P=False, method="DFT")
    pts, w = molecular_grid(mol, 100, 40, 20, 20)
    print(np.sum(w * rho))
    error = np.abs(np.array(E[:-1]) - E[-1])
    plt.scatter(range(len(error)), error)
    plt.yscale("log")
    plt.xlabel("iteration")
    plt.ylabel("|E - E_final| / hartree")
    plt.show()
