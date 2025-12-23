import numpy as np

from mol import Molecule
from basis import build_basis
from integrals import (
    build_overlap_matrix,
    build_core_hamiltonian_matrix,
    build_eri_tensor,
    contracted_eri,
)

def test_integrals_hehplus_sto3g_sanity():
    mol = Molecule.from_angstrom(
        atoms=[("He", 2, [0.0, 0.0, 0.0]), ("H", 1, [0.0, 0.0, 0.74])],
        charge=+1
    )
    basis = build_basis(mol, "STO-3G")

    # 1) Overlap matrix S
    S = build_overlap_matrix(basis)
    assert S.shape == (2, 2)
    assert np.allclose(S, S.T, atol=1e-12), "S must be symmetric"
    assert S[0, 0] > 0 and S[1, 1] > 0, "Diagonal overlaps must be positive"
    assert 0.0 < S[0, 1] < 1.0, "Off-diagonal overlap should be between 0 and 1 for this geometry"

    # 2) Core Hamiltonian H = T + V
    H = build_core_hamiltonian_matrix(basis, mol)
    assert H.shape == (2, 2)
    assert np.allclose(H, H.T, atol=1e-12), "Hcore must be symmetric"

    # 3) ERI tensor
    ERI = build_eri_tensor(basis, contracted_eri)
    assert ERI.shape == (2, 2, 2, 2)

    # Symmetry checks:
    # (μν|λσ) = (νμ|λσ)
    assert np.allclose(ERI, ERI.swapaxes(0, 1), atol=1e-12)
    # (μν|λσ) = (μν|σλ)
    assert np.allclose(ERI, ERI.swapaxes(2, 3), atol=1e-12)
    # (μν|λσ) = (λσ|μν)
    assert np.allclose(ERI, ERI.transpose(2, 3, 0, 1), atol=1e-12)

    # Positivity sanity: (μμ|μμ) should be > 0
    assert ERI[0, 0, 0, 0] > 0.0
    assert ERI[1, 1, 1, 1] > 0.0

    # S should be SPD: all eigenvalues > 0
    eigS = np.linalg.eigvalsh(S)
    assert np.all(eigS > 1e-12), f"S should be SPD, eigenvalues = {eigS}"

    # H should have negative diagonal elements (bound states)
    assert H[0,0] < 0.0 and H[1,1] < 0.0

    # Check a few permutational symmetries explicitly
    assert np.isclose(ERI[0,1,0,1], ERI[1,0,0,1], atol=1e-12)
    assert np.isclose(ERI[0,1,0,1], ERI[0,1,1,0], atol=1e-12)
    assert np.isclose(ERI[0,1,0,1], ERI[0,1,0,1], atol=1e-12)

    # Magnitude sanity: (μμ|μμ) > (μν|μν) > 0 for μ != ν
    assert ERI[0,0,0,0] > ERI[0,1,0,1] > 0.0

    # Schwarz inequality sanity: |(μν|λσ)|^2 <= (μν|μν)(λσ|λσ)
    # Pick a couple of index combinations (small K so easy)
    def schwarz_ok(mu, nu, la, si):
        lhs = ERI[mu, nu, la, si] ** 2
        rhs = ERI[mu, nu, mu, nu] * ERI[la, si, la, si]
        return lhs <= rhs + 1e-10  # tiny numerical slack

    assert schwarz_ok(0, 0, 1, 1)
    assert schwarz_ok(0, 1, 0, 1)
