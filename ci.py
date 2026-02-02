import numpy as np
from itertools import combinations
from typing import List, Tuple

Determinant = Tuple[int, int]  # 2-electron determinant

def so_index(mo: int, spin: int) -> int:
    # spin: 0 = alpha, 1 = beta
    # mo are MO index
    return 2 * mo + spin

def so_to_mo(so: int) -> int:
    return so // 2

def so_spin(so: int) -> int:
    return so % 2

def enumerate_determinants_2e(n_mo: int) -> List[Determinant]:
    """
    Enumerate all 2-electron Slater determinants
    built from 2*n_mo spin orbitals.
    """
    n_spin_orb = 2 * n_mo
    return list(combinations(range(n_spin_orb), 2))

def ao_to_mo_1e(h_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    # h_mo = C^T h_ao C
    return C.T @ h_ao @ C

def ao_to_mo_2e(eri_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Transform ERIs from AO to MO basis:
      eri_mo[p,q,r,s] = sum_{μνλσ} C[μ,p] C[ν,q] C[λ,r] C[σ,s] eri_ao[μ,ν,λ,σ]
    """
    return np.einsum("up,vq,wr,xs,uvwx->pqrs", C, C, C, C, eri_ao, optimize=True)

def h_so(P: int, Q: int, h_mo: np.ndarray) -> float:
    if so_spin(P) != so_spin(Q):
        return 0.0
    p = so_to_mo(P)
    q = so_to_mo(Q)
    return float(h_mo[p, q])

def eri_asym_so(P: int, Q: int, R: int, S: int, eri_mo_chem: np.ndarray) -> float:
    """
    Return antisymmetrized *spin-orbital* integral <PQ||RS>,
    using eri_mo_chem in CHEMIST notation: (pq|rs)_chem.

    For second quantization we need PHYSICIST integrals:
      (pq|rs)_phys = (pr|qs)_chem
    """
    p, q, r, s = so_to_mo(P), so_to_mo(Q), so_to_mo(R), so_to_mo(S)
    sp, sq, sr, ss = so_spin(P), so_spin(Q), so_spin(R), so_spin(S)

    # <PQ|RS>_phys nonzero only if spins match: P with R and Q with S
    # (pq|rs)_phys = (pr|qs)_chem  -> eri_mo_chem[p, r, q, s]
    val1 = eri_mo_chem[p, r, q, s] if (sp == sr and sq == ss) else 0.0

    # <PQ|SR>_phys = (ps|qr)_chem  -> eri_mo_chem[p, s, q, r]
    val2 = eri_mo_chem[p, s, q, r] if (sp == ss and sq == sr) else 0.0

    return float(val1 - val2)

def phase_single_sub(det: tuple[int,int], removed: int, added: int) -> int:
    """
    det is sorted (a,b). Remove 'removed' (must be in det), add 'added' (not in det),
    then sort; return +1 or -1 for the parity of the reordering.
    """
    a, b = det
    if removed == a:
        new = (added, b)
    elif removed == b:
        new = (a, added)
    else:
        raise ValueError("removed not in det")

    # Count swaps to sort 2-tuple: swap needed if new[0] > new[1]
    return -1 if new[0] > new[1] else +1

def phase_double_sub(det: tuple[int,int], new_det: tuple[int,int]) -> int:
    """
    For 2e, determinant ordering is canonical sorted (a<b). If you form new_det unsorted,
    the phase is -1 if it needs one swap to sort.
    Here we assume you already provide sorted tuples, so phase is +1.
    """
    return +1

def build_h_ci_2e(
    dets: list[tuple[int,int]],
    h_mo: np.ndarray,
    eri_mo: np.ndarray,
) -> np.ndarray:
    ndet = len(dets)
    H = np.zeros((ndet, ndet), dtype=float)

    for I, detI in enumerate(dets):
        Pi, Qi = detI
        setI = set(detI)

        for J in range(I, ndet):
            detJ = dets[J]
            Rj, Sj = detJ
            setJ = set(detJ)

            common = list(setI.intersection(setJ))
            n_common = len(common)

            if n_common == 2:
                # identical
                val = (
                    h_so(Pi, Pi, h_mo) + h_so(Qi, Qi, h_mo)
                    + eri_asym_so(Pi, Qi, Pi, Qi, eri_mo)
                )

            elif n_common == 1:
                # single substitution
                P = common[0]
                # Q in I that's not common, S in J that's not common
                Q = Qi if Pi == P else Pi
                S = Sj if Rj == P else Rj

                phase = phase_single_sub(detI, removed=Q, added=S)
                val = phase * (
                    h_so(Q, S, h_mo) + eri_asym_so(Q, P, S, P, eri_mo)
                )

            else:
                # double substitution
                # <PQ||RS>
                val = eri_asym_so(Pi, Qi, Rj, Sj, eri_mo)

            H[I, J] = val
            H[J, I] = val  # Hermitian symmetry (real)

    return H
    
def fci_energy_2e(H: np.ndarray) -> tuple[float, np.ndarray]:
    # symmetric real
    evals, evecs = np.linalg.eigh(H)
    return float(evals[0]), evecs[:, 0]
