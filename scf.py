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
    keep = s > 1e-6
    X = U[:, keep] * s[keep] ** -0.5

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
    import os
    import time
    import matplotlib.pyplot as plt
    import pandas as pd
    from systems import systems

    mol = systems(10)
    bases = {
        "STO-3G": STO3G,
        "STO-6G": STO6G,
        "3-21G": BASIS_321G,
        "6-31G": BASIS_631G,
        "SCALED": SCALED_BASIS,
    }
    repeats = 5
    rows = []
    energy_rows = []
    for name, basis in bases.items():
        system = from_pyscf(mol, basis)
        times = []
        for run in range(repeats):
            start = time.perf_counter()
            E_tot, E, C, eps, P, rho = SCF(system, method="DFT")
            times.append(time.perf_counter() - start)
            rows.append([name, len(P), run + 1, len(E), E_tot, times[-1]])
        energy_rows += [[name, i + 1, e] for i, e in enumerate(E)]
        print(f"{name}: {np.mean(times):.4f} +- {np.std(times):.4f} s")
        plt.scatter([name] * repeats, times, color="C0", alpha=0.5)
        plt.scatter(name, np.mean(times), color="red", marker="_", s=400)

    os.makedirs("data", exist_ok=True)
    df = pd.DataFrame(rows, columns=["basis", "K", "run", "iterations", "E_tot", "time_s"])
    df.to_csv("data/scf_times_HeH+.csv", index=False)
    df_E = pd.DataFrame(energy_rows, columns=["basis", "iteration", "E"])
    df_E.to_csv("data/scf_energies_HeH+.csv", index=False)

    plt.yscale("log")
    plt.xlabel("basis")
    plt.ylabel("SCF convergence time / s")
    plt.title(f"HeH+, {repeats} runs, red = mean")
    plt.show()
