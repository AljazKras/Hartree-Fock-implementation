import numpy as np
from basis import *
import pyscf

A_B = 1.8897261
A_N = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
}
rng = np.random.default_rng()
# https://www.basissetexchange.org STO3G


Angular_momentum = {
    "s": [0, 0, 0],
    "px": [1, 0, 0],
    "py": [0, 1, 0],
    "pz": [0, 0, 1],
    "dxx": [2, 0, 0],
    "dyy": [0, 2, 0],
    "dzz": [0, 0, 2],
    "dxy": [1, 1, 0],
    "dxz": [1, 0, 1],
    "dyz": [0, 1, 1],
}


def get_shells(element, basis):
    if "1s" in basis:
        return [
            (
                int(shell[1] == "p"),
                np.array(basis[shell]["alpha"]) * zeta**2,
                basis[shell]["coef"],
            )
            for shell, zeta in ZETA[element].items()
        ]
    return basis[element]


class Basis:
    def __init__(self, center, l, alpha, coef, orbital):
        self.center = np.array(center)
        self.alpha = np.array(alpha)
        self.angular = Angular_momentum[orbital.lstrip("0123456789")]
        self.orbital = orbital
        self.N = (2 * self.alpha / np.pi) ** 0.75 * (4 * self.alpha) ** (l / 2)

        a = np.add.outer(self.alpha, self.alpha)
        c = self.N * np.array(coef)
        norm = c @ ((np.pi / a) ** 1.5 / (2 * a) ** l) @ c
        self.coef = np.array(coef) / np.sqrt(norm)


# not the cleanest code


class Nucleus:
    def __init__(self, element, charge=None, position: np.ndarray = None, basis=STO6G):
        self.element = element
        if charge == None:
            self.charge = A_N[element]
        else:
            self.charge = charge

        if position is not None:
            self.position = np.array(position, dtype=float)
        else:
            self.position = np.array(rng.normal(0, [1, 1, 1]), dtype=float)

        self.basis = []
        n = [1, 2]
        for l, alpha, coef in get_shells(element, basis):
            for kind in (["s"], ["px", "py", "pz"])[l]:
                self.basis.append(Basis(self.position, l, alpha, coef, f"{n[l]}{kind}"))
            n[l] += 1


class System:

    def __init__(self, nuclei, electrons=None, charge=0, xyz=False, basis=STO6G):
        if not xyz:
            self.nuclei = list(nuclei)
            c_nuc = sum(nucleus.charge for nucleus in self.nuclei)
            if electrons is None:
                self.electrons = c_nuc - charge
                self.charge = charge
            else:
                self.electrons = electrons
                self.charge = c_nuc - electrons

        elif xyz:
            # it's actually ORCA input
            print("Enter xyz:")
            lines = []
            while True:
                line = input()
                if line.strip() == "*" or line == "":
                    break
                lines.append(line.strip().split())

            self.charge = int(lines[0][2])
            self.electrons = (
                np.sum([A_N[l[0]] for l in lines[1:]], axis=0) - self.charge
            )
            self.nuclei = [
                Nucleus(
                    element=line[0],
                    charge=A_N[line[0]],
                    position=np.array(line[1:4], dtype=float) * A_B,
                    basis=basis,
                )
                for line in lines[1:]
            ]

        if self.electrons % 2 != 0:
            raise ValueError("The number of electrons is not even.")

    def atom_charges(self):
        return np.array([nuc.charge for nuc in self.nuclei])

    def atom_coords(self):
        return np.array([nuc.position for nuc in self.nuclei])


# xx = System(nuclei = [Nucleus("He", 2, )], electrons = 4, xyz = True)
# print(xx.nuclei[0].position)
