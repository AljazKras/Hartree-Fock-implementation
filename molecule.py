import numpy as np
import pyscf
A_B = 1.8897261
A_N = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5,"C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10}
rng = np.random.default_rng()
#https://www.basissetexchange.org STO3G
ZETA = {
    "H":  {"1s": 1.24},
    "He": {"1s": 2.0925},
    "Li": {"1s": 2.69, "2s": 0.80, "2p": 0.80},
    "Be": {"1s": 3.68, "2s": 1.15, "2p": 1.15},
    "B":  {"1s": 4.68, "2s": 1.50, "2p": 1.50},
    "C":  {"1s": 5.67, "2s": 1.72, "2p": 1.72},
    "N":  {"1s": 6.67, "2s": 1.95, "2p": 1.95},
    "O":  {"1s": 7.66, "2s": 2.25, "2p": 2.25},
    "F":  {"1s": 8.65, "2s": 2.55, "2p": 2.55},
    "Ne": {"1s": 9.64, "2s": 2.88, "2p": 2.88},
}

ZETA_SZABO = {"H": {"1s": 1.24}, "He": {"1s": 2.0925}}

STO3G = {
    "1s": {"alpha": [2.22766, 0.405771, 0.109818],
           "coef":  [0.154329, 0.535328, 0.444635]},
    "2s": {"alpha": [0.994203, 0.231031, 0.0751386],
           "coef":  [-0.0999672, 0.399515, 0.700115]},
    "2p": {"alpha": [0.994203, 0.231031, 0.0751386],
           "coef":  [0.155916, 0.607684, 0.391957]},
}

STO6G = {
    "1s": {"alpha": [23.10303149, 4.235915534, 1.185056519,
                     0.4070988982, 0.1580884151, 0.06510953954],
           "coef":  [0.009163596281, 0.04936149294, 0.1685383049,
                     0.3705627997, 0.4164915298, 0.1303340841]},
    "2s": {"alpha": [10.30869372, 2.040359519, 0.6341422177,
                     0.2439773685, 0.1059595374, 0.04856900860],
           "coef":  [-0.01325278809, -0.04699171014, -0.03378537151,
                     0.2502417861, 0.5951172526, 0.2407061763]},
    "2p": {"alpha": [10.30869372, 2.040359519, 0.6341422177,
                     0.2439773685, 0.1059595374, 0.04856900860],
           "coef":  [0.003759696623, 0.03767936984, 0.1738967435,
                     0.4180364347, 0.4258595477, 0.1017082955]},
}


Angular_momentum = {
    "s":   [0, 0, 0],
    "px":  [1, 0, 0],
    "py":  [0, 1, 0],
    "pz":  [0, 0, 1],
    "dxx": [2, 0, 0],
    "dyy": [0, 2, 0],
    "dzz": [0, 0, 2],
    "dxy": [1, 1, 0],
    "dxz": [1, 0, 1],
    "dyz": [0, 1, 1],
}
class Basis:
    def __init__(self, center, element, orbital,basis = STO6G):
        shell = orbital[:2]
        kind = orbital[1:]
        self.center = np.array(center)
        self.alpha= np.array(basis[shell]["alpha"]) * ZETA[element][shell] ** 2
        self.coef= np.array(basis[shell]["coef"])
        self.angular = Angular_momentum[kind]
        self.orbital = orbital
        if "s" in shell:

            self.N = np.array((2 * self.alpha / np.pi) ** 0.75)

        elif "p" in shell:

            self.N = np.array(np.sqrt(4*self.alpha) *(2 * self.alpha / np.pi) ** 0.75)

        elif "d" in shell:
            raise ValueError(f"No d orbital support yet")

# not the cleanest code

class Nucleus:
    def __init__(self, element, charge= None, position: np.ndarray = None, basis=STO6G):
        self.element = element
        if charge == None:
            self.charge = A_N[element]
        else:
            self.charge = charge

        if position is not None:
            self.position = np.array(position, dtype=float)
        else:
            self.position = np.array(rng.normal(0,[1,1,1]), dtype=float)

        if A_N[element] <=2:
            orbitals = ["1s"]
        elif A_N[element]<=10:
            orbitals = ["1s", "2s", "2px", "2py", "2pz"]
        else:
            raise ValueError(f"{element}: only H–Ne support")

        self.basis = [Basis(self.position, self.element, orbital, basis)
                      for orbital in orbitals]

class System:

    def __init__(self,nuclei, electrons = None, charge = 0, xyz = False):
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
            self.electrons = np.sum([A_N[l[0]] for l in lines[1:]], axis = 0) - self.charge
            self.nuclei = [Nucleus(element = line[0], charge = A_N[line[0]], position= np.array(line[1:4], dtype=float) * A_B) for line in lines[1:]]

        if self.electrons % 2 != 0:
            raise ValueError("The number of electrons is not even.")

    def atom_charges(self):
        return np.array([nuc.charge for nuc in self.nuclei])

    def atom_coords(self):
        return np.array([nuc.position for nuc in self.nuclei])


#xx = System(nuclei = [Nucleus("He", 2, )], electrons = 4, xyz = True)
#print(xx.nuclei[0].position)