from mol import Molecule
from basis import build_basis
from scf import rhf_scf, SCFOptions
import psi4

mol = Molecule.from_angstrom(
    atoms=[("He",2,[0,0,0]), ("H",1,[0,0,0.74])],
    charge=+1
)
basis = build_basis(mol, "STO-3G")

res = rhf_scf(mol, basis, SCFOptions(verbose=True))
print("Converged:", res.converged)
print("E_tot:", res.E_tot)
