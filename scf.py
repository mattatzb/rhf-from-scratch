# scf.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np

from mol import Molecule
from basis import ContractedGTO
from integrals import (
    build_overlap_matrix,
    build_core_hamiltonian_matrix,
    build_eri_tensor,
    contracted_eri,
)

# ============================================================
# 0) Data containers
# ============================================================

@dataclass
class SCFOptions:
    max_iter: int = 50
    e_tol: float = 1e-10          # energy convergence
    p_tol: float = 1e-8           # density convergence (RMS or max)
    damping: float = 0.0          # 0 -> none, else in [0,1)
    verbose: bool = True


@dataclass
class SCFResult:
    converged: bool
    n_iter: int
    E_elec: float
    E_tot: float
    eps: np.ndarray              # orbital energies
    C: np.ndarray                # MO coeffs
    P: np.ndarray                # density matrix
    F: np.ndarray                # final Fock matrix
    S: np.ndarray
    Hcore: np.ndarray
    Enuc: float
    history: Dict[str, list]


# ============================================================
# 1) Linear algebra utilities
# ============================================================

def symmetric_orthogonalizer(S: np.ndarray, thresh: float = 1e-12) -> np.ndarray:
    """
    Build X = S^{-1/2} using symmetric orthogonalization.
    S must be symmetric positive definite.
    """
    s, U = np.linalg.eigh(S)
    if np.any(s < thresh):
        raise ValueError(f"S not SPD. Small/negative eigenvalues: {s}")
    X = U @ np.diag(s**-0.5) @ U.T
    return X


def diagonalize_fock(F: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve generalized eigenproblem FC = S C eps via orthogonalization:
      F' = X^T F X,  F' C' = C' eps,  C = X C'
    Returns (eps, C).
    """
    Fp = X.T @ F @ X
    eps, Cp = np.linalg.eigh(Fp)
    C = X @ Cp
    return eps, C


# ============================================================
# 2) RHF core steps
# ============================================================

def build_density(C: np.ndarray, nocc: int) -> np.ndarray:
    """
    RHF density: P_{μν} = 2 Σ_{i=1}^{nocc} C_{μi} C_{νi}
    """
    Cocc = C[:, :nocc]
    return 2.0 * (Cocc @ Cocc.T)


def build_fock(Hcore: np.ndarray, ERI: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    RHF Fock: F_{μν} = H_{μν} + Σ_{λσ} P_{λσ} [ (μν|λσ) - 1/2 (μλ|νσ) ]
    Uses chemist's notation ERI[μ,ν,λ,σ] = (μν|λσ).
    """
    K = Hcore.shape[0]
    F = Hcore.copy()

    # Naive O(K^4) build (fine for K=2; later optimize with einsum)
    for mu in range(K):
        for nu in range(K):
            g = 0.0
            for lam in range(K):
                for sig in range(K):
                    g += P[lam, sig] * (ERI[mu, nu, lam, sig] - 0.5 * ERI[mu, lam, nu, sig])
            F[mu, nu] += g
    return F


def electronic_energy(P: np.ndarray, Hcore: np.ndarray, F: np.ndarray) -> float:
    """
    E_elec = 1/2 Σ_{μν} P_{μν} (H_{μν} + F_{μν})
    """
    return 0.5 * np.sum(P * (Hcore + F))


# ============================================================
# 3) High-level SCF driver
# ============================================================

def rhf_scf(
    mol: Molecule,
    basis: list[ContractedGTO],
    opts: Optional[SCFOptions] = None,
) -> SCFResult:
    if opts is None:
        opts = SCFOptions()

    nocc = mol.n_occ_rhf()

    # --- Integrals (constant through SCF) ---
    S = build_overlap_matrix(basis)
    Hcore = build_core_hamiltonian_matrix(basis, mol)
    ERI = build_eri_tensor(basis, contracted_eri)
    Enuc = mol.nuclear_repulsion()

    # --- Orthogonalizer ---
    X = symmetric_orthogonalizer(S)

    # --- Initial guess: diagonalize core Hamiltonian ---
    eps, C = diagonalize_fock(Hcore, X)
    P = build_density(C, nocc)

    history = {"E_elec": [], "E_tot": [], "dP": [], "dE": []}
    converged = False
    E_elec_old = None

    for it in range(1, opts.max_iter + 1):
        F = build_fock(Hcore, ERI, P)

        eps, C = diagonalize_fock(F, X)
        P_new = build_density(C, nocc)

        # Optional damping: P <- (1-d)*P_new + d*P
        if opts.damping and opts.damping > 0.0:
            d = float(opts.damping)
            P_new = (1.0 - d) * P_new + d * P

        E_elec = electronic_energy(P_new, Hcore, F)
        E_tot = E_elec + Enuc

        dP = np.linalg.norm(P_new - P)  # Frobenius norm
        history["E_elec"].append(E_elec)
        history["E_tot"].append(E_tot)
        history["dP"].append(dP)
        if E_elec_old is None:
            history["dE"].append(None)
        else:
            history["dE"].append(float(E_elec - E_elec_old))

        if opts.verbose:
            if E_elec_old is None:
                print(f"iter {it:3d}  E_tot = {E_tot:+.12f}  dP = {dP:.3e}")
            else:
                dE = E_elec - E_elec_old
                print(f"iter {it:3d}  E_tot = {E_tot:+.12f}  dE = {dE:+.3e}  dP = {dP:.3e}")

        # Convergence test
        if E_elec_old is not None:
            dE = abs(E_elec - E_elec_old)
            if dE < opts.e_tol and dP < opts.p_tol:
                converged = True
                P = P_new
                break

        E_elec_old = E_elec
        P = P_new

    # Final energy recompute using final P and F (optional consistency)
    F_final = build_fock(Hcore, ERI, P)
    E_elec_final = electronic_energy(P, Hcore, F_final)
    E_tot_final = E_elec_final + Enuc

    return SCFResult(
        converged=converged,
        n_iter=it,
        E_elec=E_elec_final,
        E_tot=E_tot_final,
        eps=eps,
        C=C,
        P=P,
        F=F_final,
        S=S,
        Hcore=Hcore,
        Enuc=Enuc,
        history=history,
    )
