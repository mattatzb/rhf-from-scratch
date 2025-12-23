# mol.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903  # CODATA value (Å -> bohr)

@dataclass(frozen=True)
class Atom:
    Z: int
    R: np.ndarray            # shape (3,), in bohr
    symbol: Optional[str] = None

    def __post_init__(self):
        r = np.asarray(self.R, dtype=float)
        if r.shape != (3,):
            raise ValueError(f"Atom.R must be shape (3,), got {r.shape}")
        object.__setattr__(self, "R", r)

class Molecule:
    def __init__(self, atoms: List[Atom], charge: int = 0):
        if len(atoms) == 0:
            raise ValueError("Molecule must contain at least one atom.")
        self.atoms = atoms
        self.charge = int(charge)

    @classmethod
    def from_angstrom(cls, atoms: List[tuple], charge: int = 0) -> "Molecule":
        """
        atoms: list of tuples like (Z, [x,y,z]) or (symbol, Z, [x,y,z]) in Angstrom
        Converts coordinates to bohr.
        """
        parsed: List[Atom] = []
        for item in atoms:
            if len(item) == 2:
                Z, R_ang = item
                sym = None
            elif len(item) == 3:
                sym, Z, R_ang = item
            else:
                raise ValueError("Atom tuple must be (Z, R) or (symbol, Z, R).")

            R_bohr = np.asarray(R_ang, dtype=float) * BOHR_PER_ANGSTROM
            parsed.append(Atom(Z=int(Z), R=R_bohr, symbol=sym))
        return cls(parsed, charge=charge)

    def n_electrons(self) -> int:
        return sum(a.Z for a in self.atoms) - self.charge

    def n_occ_rhf(self) -> int:
        ne = self.n_electrons()
        if ne % 2 != 0:
            raise ValueError(f"RHF requires even #electrons, got {ne}")
        return ne // 2

    def nuclear_repulsion(self) -> float:
        """E_nn in Hartree (atomic units)."""
        e = 0.0
        for i in range(len(self.atoms)):
            Zi, Ri = self.atoms[i].Z, self.atoms[i].R
            for j in range(i + 1, len(self.atoms)):
                Zj, Rj = self.atoms[j].Z, self.atoms[j].R
                Rij = np.linalg.norm(Ri - Rj)
                e += Zi * Zj / Rij
        return e

    def distance(self, i: int, j: int) -> float:
        return float(np.linalg.norm(self.atoms[i].R - self.atoms[j].R))

    def geometry_array(self) -> np.ndarray:
        """Return array of shape (Natoms, 3) in bohr."""
        return np.vstack([a.R for a in self.atoms])

