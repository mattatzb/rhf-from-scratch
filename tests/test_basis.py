import numpy as np

from mol import Molecule, BOHR_PER_ANGSTROM
from basis import build_basis

def test_basis_hehplus_sto3g():
    mol = Molecule.from_angstrom(
        atoms=[("He", 2, [0.0, 0.0, 0.0]), ("H", 1, [0.0, 0.0, 0.74])],
        charge=+1
    )

    basis = build_basis(mol, "STO-3G")

    # Expect: He 1s + H 1s = 2 basis functions in minimal STO-3G
    assert len(basis) == 2, f"Expected 2 basis functions, got {len(basis)}"

    # Both should be s-type
    assert all(bf.L == 0 for bf in basis), "Expected only s shells (L=0) for HeH+ STO-3G"

    # Each is STO-3G contracted from 3 primitives
    assert all(len(bf.primitives) == 3 for bf in basis), "Expected 3 primitives per contracted STO-3G function"

    # Atom assignment: basis[0] should be on He (atom 0), basis[1] on H (atom 1)
    assert basis[0].atom_index == 0
    assert basis[1].atom_index == 1

    # Centers: He at origin, H at z = 0.74 Å in bohr
    z_bohr = 0.74 * BOHR_PER_ANGSTROM
    he_center = basis[0].primitives[0].center
    h_center  = basis[1].primitives[0].center
    assert np.allclose(he_center, np.array([0.0, 0.0, 0.0]))
    assert np.allclose(h_center,  np.array([0.0, 0.0, z_bohr]), atol=1e-12)

    # Sanity check exponents (from standard STO-3G tables / BSE)
    he_exps = sorted([p.alpha for p in basis[0].primitives], reverse=True)
    h_exps  = sorted([p.alpha for p in basis[1].primitives], reverse=True)

    assert np.allclose(he_exps, [6.362421394, 1.158922999, 0.3136497915], rtol=0, atol=1e-10)
    assert np.allclose(h_exps,  [3.425250914, 0.6239137298, 0.1688554040], rtol=0, atol=1e-10)

test_basis_hehplus_sto3g()