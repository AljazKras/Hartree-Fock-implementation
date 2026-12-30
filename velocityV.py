import copy
import systems
from scf import *
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from ase import Atoms
from matplotlib.animation import FuncAnimation
from pyscf.data import elements
from molecule import System, Nucleus, STO3G, STO6G, BASIS_631G, BASIS_321G, A_N

BTOA = 0.529177
AMU = 1822.888486
AU_FS = 0.0241888

manual_implemenation_calculations = True
basis_set = "STO6G"


def from_pyscf(mol, basis=STO6G):
    nuclei = [
        Nucleus(mol.atom_pure_symbol(i), position=mol.atom_coord(i), basis=basis)
        for i in range(mol.natm)
    ]
    return System(nuclei, charge=mol.charge)


BASES = {"sto-3g": STO3G, "sto-6g": STO6G, "6-31g": BASIS_631G, "3-21g": BASIS_321G}


# helpers that work for both gto.Mole and System


def with_coords(mol, coords):
    """copy of the molecule with new coordinates (N,3) in Bohr"""
    coords = np.asarray(coords, float)
    if isinstance(mol, gto.Mole):
        return mol.set_geom_(coords, unit="Bohr", inplace=False)

    new = copy.deepcopy(mol)
    for nuc, position in zip(new.nuclei, coords):
        nuc.position = position.copy()
        for b in nuc.basis:
            b.center = position.copy()
    return new


def symbols(mol):
    if isinstance(mol, gto.Mole):
        return [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    return [nuc.element for nuc in mol.nuclei]


def masses(mol):
    """atomic masses (N,) in units of electron mass"""
    if isinstance(mol, gto.Mole):
        return mol.atom_mass_list(isotope_avg=True) * AMU
    return np.array([elements.MASSES[A_N[nuc.element]] for nuc in mol.nuclei]) * AMU


def energy(coords, mol, method=SCF, return_P=False, previous_P=None):
    """coords (N,3) in Bohr, mol is a gto.Mole or a System; returns E or (E, P)"""

    m = with_coords(mol, coords)
    # a System always uses our integrals, a gto.Mole only if the flag is on
    if manual_implemenation_calculations and isinstance(mol, gto.Mole):
        m = from_pyscf(m, basis=BASES[mol.basis.lower()])

    # SCF returns a 5-tuple for System without return_P, so always ask for (E, P)
    E, P = method(m, max_iter=1000, return_P=True, previous_p=previous_P)
    return (E, P) if return_P else E


def forces(coords, mol, h=10**-3, method=SCF, bar=None, P=None):
    F = np.zeros_like(coords)
    coords = np.asarray(coords, dtype=float)
    for atom in range(len(coords)):

        for k in range(3):

            coords_hp = coords.copy()
            coords_np = coords.copy()
            coords_hp[atom, k] += h
            coords_np[atom, k] -= h
            energy_hp = energy(coords_hp, mol, method, previous_P=P)
            energy_np = energy(coords_np, mol, method, previous_P=P)
            F[atom, k] = -(energy_hp - energy_np) / (2 * h)
            if bar is not None:
                bar.update(2)
    return F


def print_scf_stats(step, steps):
    calls, failed = scf_stats["calls"], scf_stats["failed"]
    mean = scf_stats["iterations"] / max(calls, 1)
    # tqdm.write does not break the progress bar
    tqdm.write(
        f"korak {step}/{steps}: SCF klicev {calls}, "
        f"neskonvergiranih {failed}, povprecno {mean:.1f} iteracij"
    )


def velocity_verlet(
    mol,
    steps=200,
    dt=0.001,
    v0=None,
    dampen=1,
    method=SCF,
    manual_implementation=False,
    stats_every=10,
):
    """stats_every: print SCF statistics every that many steps (and after the last), 0 = never"""

    reset_scf_stats()
    R = mol.atom_coords().copy()  #
    m = masses(mol)[:, None]  # electron masses
    v = np.zeros_like(R) if v0 is None else np.asarray(v0, float)  # Starting velocity
    bar = tqdm(total=(steps + 1) * (6 * len(R) + 1), desc="Simulacija", unit="SCF")
    E0, P0 = energy(R, mol, method, return_P=True)
    bar.update(1)
    F = forces(R, mol, method=method, bar=bar, P=P0)  # starting forces

    traj, E_pot, E_kin, Ps = [R.copy()], [E0], [0.5 * np.sum(m * v**2)], [P0]

    # velocity verlet loop
    for step in range(steps):
        bar.set_postfix_str(f"korak {step + 1}/{steps}")
        v += 0.5 * dt * F / m  # half a step with previous force
        R += dt * v

        # energy first, so forces start from the density at this geometry
        E_i, P_i = energy(R, mol, method, return_P=True, previous_P=Ps[-1])
        bar.update(1)

        F = forces(R, mol, method=method, bar=bar, P=P_i)
        v += 0.5 * dt * F / m
        v *= dampen

        traj.append(R.copy())
        E_pot.append(E_i)
        E_kin.append(0.5 * np.sum(m * v**2))
        Ps.append(P_i)

        if stats_every and ((step + 1) % stats_every == 0 or step + 1 == steps):
            print_scf_stats(step + 1, steps)

    bar.close()

    t = np.arange(steps + 1) * dt * AU_FS  # fs

    return t, np.array(traj), np.array(E_pot), np.array(E_kin), Ps


if __name__ == "__main__":

    mol = systems.systems(4)

    # t, traj, E_pot, E_kin, Ps = velocity_verlet(mol, steps=20, dt=10.0)

    t, traj, E_pot, E_kin, Ps = velocity_verlet(
        mol, steps=2, dt=10, v0=None, dampen=1, method=KS, manual_implementation=True
    )

    simboli = symbols(mol)
    slike = [Atoms(simboli, positions=R * BTOA) for R in traj]
    # view(slike)

    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(E_pot - E_pot[-1], "o-")
    ax[0].set_ylabel("E − E_min / hartree")
    ax[1].axhline(4.5e-4, ls="--", c="gray")
    ax[1].set_ylabel("max |F|")
    ax[1].set_xlabel("korak")
    plt.show()

    z0 = traj[0][0, 2]
    # window centered on the molecule, covers all atoms in the whole trajectory
    margin = 4.0  # bohr
    xy_min = traj[:, :, :2].min(axis=(0, 1)) - margin
    xy_max = traj[:, :, :2].max(axis=(0, 1)) + margin
    x = np.linspace(xy_min[0], xy_max[0], 150)
    y = np.linspace(xy_min[1], xy_max[1], 150)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z0)])
    levels = np.linspace(-4, 0.5, 60)

    width, height = xy_max - xy_min
    scale = 7 / max(width, height)  # figure follows the shape of the window
    fig, ax = plt.subplots(
        figsize=(width * scale + 1, height * scale + 1), layout="constrained"
    )

    def frame(i):
        ax.clear()
        ao = eval_ao(with_coords(mol, traj[i]), pts)
        rho = np.einsum("pu,uv,pv->p", ao, Ps[i], ao).reshape(X.shape)
        ax.contourf(
            X, Y, np.log10(rho + 1e-10), levels=levels, cmap="viridis", extend="both"
        )
        ax.scatter(traj[i][:, 0], traj[i][:, 1], c="red", s=30)
        ax.set_aspect("equal")
        ax.set_title(f"step {i}")

    ani = FuncAnimation(fig, frame, frames=len(Ps), interval=100)
    ani.save("density.gif", writer="pillow")
    plt.show()
