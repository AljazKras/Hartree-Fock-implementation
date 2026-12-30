from pyscf import gto


def systems(r=1):

    # Szabo reference HeH+
    if r == 10:
        mol = gto.M(
            atom="""
            He  0.000000  0.000000  0.000000
            H   0.000000  0.000000  1.463200
            """,
            unit="Bohr",
            basis="sto-3g",
            charge=1,
            spin=0,
        )

    elif r == 1:
        mol = gto.M(
            atom="""
            O   0.000000   0.000000   0.000000
            H   1.430429   1.107157   0.000000
            H  -1.430429   1.107157   0.000000
            """,
            unit="Bohr",
            basis="sto-3g",
        )
    elif r == 2:
        mol = gto.M(
            atom="""H 0 0 -1.064
                C 0 0 0
                N 0 0 1.156""",
            unit="Bohr",
            basis="sto-3g",
        )
    elif r == 3:
        mol = gto.M(
            atom="""
            H   1.430429   1.107157   0.000000
            H  -1.430429   1.107157   0.000000
            """,
            unit="Bohr",
            charge=0,
            basis="sto-3g",
        )
    elif r == 5:
        mol = gto.M(
            atom="""
            H   1.430429   1.107157   0.000000
            H  -1.430429   0.107157   0.000000
            H   1.430429   -1.107157   0.000000
            H  -1.430429   -1.107157   0.000000
            """,
            unit="Bohr",
            charge=0,
            basis="sto-3g",
        )
    elif r == 4:
        mol = gto.M(
            atom="""
            N   2.494438   0.000000   0.000000
            N   1.247219   2.160247   0.000000
            N  -1.247219   2.160247   0.000000
            N  -2.494438   0.000000   0.000000
            N  -1.247219  -2.160247   0.000000
            N   1.247219  -2.160247   0.000000
            """,
            unit="Bohr",
            basis="sto-3g",
        )

    elif r == 6:
        mol = gto.M(
            atom="""
            N   2.494438   0.000000   0.000000
            N   1.247219   2.160247   0.000000
            N  -1.247219   2.160247   0.000000
            N  -2.494438   0.000000   0.000000
            N  -1.247219  -2.160247   0.000000
            N   1.247219  -2.160247   0.000000
            """,
            unit="Bohr",
            basis="sto-3g",
        )

    else:
        raise ValueError(f"Unknown system: {r}")

    return mol
