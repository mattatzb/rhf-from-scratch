from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List
import numpy as np
from math import erf, sqrt, pi, exp

from mol import Molecule
from basis import ContractedGTO


# ============================================================
# 0) Small utilities
# ============================================================
_norm_cache: dict[float, float] = {}


def norm_s(alpha: float) -> float:
    """Normalization for an s-type primitive Gaussian."""
    return (2.0 * alpha / pi) ** (3.0 / 4.0)


def norm_s_cached(alpha: float) -> float:
    if alpha not in _norm_cache:
        _norm_cache[alpha] = norm_s(alpha)
    return _norm_cache[alpha]

def dist2(A: np.ndarray, B: np.ndarray) -> float:
    """Squared distance |A-B|^2."""
    d = A - B
    return float(np.dot(d, d))


def gaussian_product_center(alpha: float, A: np.ndarray, beta: float, B: np.ndarray) -> np.ndarray:
    """Gaussian product center P = (alpha*A + beta*B) / (alpha+beta)."""
    p = alpha + beta
    return (alpha * A + beta * B) / p


def F0(T: float) -> float:
    """
    Function F0(T).
    Stable small-T handling.
    """
    if T < 1e-10:
        # Taylor expansion around T=0 to avoid division by zero
        return 1.0 - T / 3.0 + T**2 / 10.0
    
    return 0.5 * sqrt(pi / T) * erf(sqrt(T))


def gaussian_mu(alpha: float, beta: float) -> float:
    """Gaussian mu value for two primitives with exponents alpha, beta."""
    return (alpha * beta) / (alpha + beta)


def gaussian_K(alpha: float, beta: float, A: np.ndarray, B: np.ndarray) -> float:
    """Gaussian K value for two primitives with exponents alpha, beta and centers A, B."""
    rab2 = dist2(A, B)
    return exp(- gaussian_mu(alpha, beta) * rab2)

# ============================================================
# Helpers: pair data structure
# ============================================================
@dataclass(frozen=True)
class PairData:
    a: float
    b: float
    N_a: float
    N_b: float
    A: np.ndarray
    B: np.ndarray
    p: float
    mu: float
    Rab2: float
    Kab: float
    P: np.ndarray  # Gaussian product center

def make_pair(alpha: float, A: np.ndarray, beta: float, B: np.ndarray) -> PairData:
    N_alpha = norm_s_cached(alpha)
    N_beta  = norm_s_cached(beta)
    p = alpha + beta
    mu = gaussian_mu(alpha, beta)
    Rab2 = dist2(A, B)
    Kab = exp(-mu * Rab2)
    P = gaussian_product_center(alpha, A, beta, B)
    return PairData(a=alpha, b=beta, N_a=N_alpha, N_b=N_beta, A=A, B=B, p=p, mu=mu, Rab2=Rab2, Kab=Kab, P=P)

# ============================================================
# 1) Primitive (s-type) integrals
# ============================================================

def primitive_overlap(pair: PairData) -> float:
    """Overlap integral S_ab between two s-type primitive Gaussians."""
    return pair.N_a * pair.N_b * (pi / pair.p) ** (3.0 / 2.0) * pair.Kab

def primitive_kinetic(pair: PairData) -> float:
    """Kinetic energy integral T_ab between two s-type primitive Gaussians."""
    return pair.N_a * pair.N_b * pair.mu * (3.0 - 2.0 * pair.mu * pair.Rab2) * (pi / pair.p) ** (3.0 / 2.0) * pair.Kab

def primitive_nuclear_attraction(pair: PairData, C: np.ndarray, Z_C: float) -> float:
    """Nuclear attraction integral V_ab between two s-type primitive Gaussians and nucleus C with charge Z_C."""
    RPC2 = dist2(pair.P, C)
    T = pair.p * RPC2
    return - Z_C * pair.N_a * pair.N_b * (2.0 * pi / pair.p) * pair.Kab * F0(T)

def primitive_eri(pair_ab: PairData, pair_cd: PairData) -> float:
    """Electron repulsion integral (ab|cd) between four s-type primitive Gaussians."""
    p = pair_ab.p
    q = pair_cd.p
    N_conc = pair_ab.N_a * pair_ab.N_b * pair_cd.N_a * pair_cd.N_b
    P = pair_ab.P
    Q = pair_cd.P
    T = ((p * q) / (p + q)) * dist2(P, Q)
    return N_conc * ((2.0 * pi ** 2.5) / (p * q * sqrt(p + q))) * pair_ab.Kab * pair_cd.Kab * F0(T)

# ============================================================
# 2) Contracted integrals
# ============================================================

def contracted_overlap(bf_a: ContractedGTO, bf_b: ContractedGTO) -> float:
    """Overlap integral S_mu_nu between two contracted Gaussians."""
    if bf_a.L != 0 or bf_b.L != 0:
        raise NotImplementedError("Only s shells (L=0) supported for now.")
    S = 0.0
    for prim_a in bf_a.primitives:
        for prim_b in bf_b.primitives:
            S += prim_a.coeff * prim_b.coeff * primitive_overlap(
                make_pair(prim_a.alpha, prim_a.center, prim_b.alpha, prim_b.center)
            )
    return S

def contracted_kinetic(bf_a: ContractedGTO, bf_b: ContractedGTO) -> float:
    """Kinetic energy integral T_mu_nu between two contracted Gaussians."""
    if bf_a.L != 0 or bf_b.L != 0:
        raise NotImplementedError("Only s shells (L=0) supported for now.")

    T = 0.0
    for prim_a in bf_a.primitives:
        for prim_b in bf_b.primitives:
            T += prim_a.coeff * prim_b.coeff * primitive_kinetic(
                make_pair(prim_a.alpha, prim_a.center, prim_b.alpha, prim_b.center)
            )
    return T

def contracted_nuclear_attraction(bf_a: ContractedGTO, bf_b: ContractedGTO, mol: Molecule) -> float:
    """Nuclear attraction integral V_mu_nu between two contracted Gaussians and all nuclei in the molecule."""
    if bf_a.L != 0 or bf_b.L != 0:
        raise NotImplementedError("Only s shells (L=0) supported for now.")
    V = 0.0
    for prim_a in bf_a.primitives:
        for prim_b in bf_b.primitives:
            pair = make_pair(prim_a.alpha, prim_a.center, prim_b.alpha, prim_b.center)
            cab = prim_a.coeff * prim_b.coeff
            for atom in mol.atoms:
                V += cab * primitive_nuclear_attraction(
                    pair,
                    C=atom.R,
                    Z_C=atom.Z
                )
    return V

def contracted_eri(bf_a: ContractedGTO, bf_b: ContractedGTO, bf_c: ContractedGTO, bf_d: ContractedGTO) -> float:
    """Electron repulsion integral (mu nu|lambda sigma) between four contracted Gaussians."""
    if bf_a.L != 0 or bf_b.L != 0 or bf_c.L != 0 or bf_d.L != 0:
        raise NotImplementedError("Only s shells (L=0) supported for now.")
    eri = 0.0
    for prim_a in bf_a.primitives:
        for prim_b in bf_b.primitives:
            pair_ab = make_pair(prim_a.alpha, prim_a.center, prim_b.alpha, prim_b.center)
            cab = prim_a.coeff * prim_b.coeff
            for prim_c in bf_c.primitives:
                for prim_d in bf_d.primitives:
                    pair_cd = make_pair(prim_c.alpha, prim_c.center, prim_d.alpha, prim_d.center)
                    cd = prim_c.coeff * prim_d.coeff
                    eri += cab * cd * primitive_eri(pair_ab, pair_cd)
    return eri

# ============================================================
# 3) Integral builders
# ============================================================

def build_one_electron_integral_matrix(
    basis: List[ContractedGTO],
    integral_func: Callable[..., float],
    *args,
) -> np.ndarray:
    """Build a general integral matrix using the provided integral function."""
    nbf = len(basis)
    mat = np.zeros((nbf, nbf), dtype=float)
    for mu in range(nbf):
        for nu in range(nbf):
            mat[mu, nu] = integral_func(basis[mu], basis[nu], *args)
    return mat

def build_overlap_matrix(basis: List[ContractedGTO]) -> np.ndarray:
    """Build the overlap integral matrix S."""
    return build_one_electron_integral_matrix(basis, contracted_overlap)

def build_core_hamiltonian_matrix(basis: List[ContractedGTO], mol: Molecule) -> np.ndarray:
    """Build the core Hamiltonian matrix H = T + V."""
    T = build_one_electron_integral_matrix(basis, contracted_kinetic)
    V = build_one_electron_integral_matrix(basis, contracted_nuclear_attraction, mol)
    H = T + V
    return H

def pair_index(i: int, j: int) -> int:
    """Map a pair of basis function indices (i,j) to a unique index for storing ERIs."""
    if i < j:
        i, j = j, i
    return i * (i + 1) // 2 + j

def build_eri_tensor(basis: list[ContractedGTO], contracted_eri_fn) -> np.ndarray:
    """
    Build full ERI tensor (μν|λσ) with permutational symmetry.
    contracted_eri_fn must compute (μν|λσ) for four ContractedGTOs (s-only for now).
    """
    K = len(basis)
    eri4 = np.zeros((K, K, K, K), dtype=float)

    for mu in range(K):
        for nu in range(mu + 1):          # nu <= mu
            ij = pair_index(mu, nu)

            for lam in range(K):
                for sig in range(lam + 1):  # sig <= lam
                    kl = pair_index(lam, sig)

                    # Compute only for "unique" pair ordering ij >= kl
                    if ij < kl:
                        continue

                    val = contracted_eri_fn(basis[mu], basis[nu], basis[lam], basis[sig])

                    # Fill the 8 symmetric permutations
                    eri4[mu, nu, lam, sig] = val
                    eri4[nu, mu, lam, sig] = val
                    eri4[mu, nu, sig, lam] = val
                    eri4[nu, mu, sig, lam] = val

                    eri4[lam, sig, mu, nu] = val
                    eri4[sig, lam, mu, nu] = val
                    eri4[lam, sig, nu, mu] = val
                    eri4[sig, lam, nu, mu] = val

    return eri4

