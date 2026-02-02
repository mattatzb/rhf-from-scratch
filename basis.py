# basis.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import json
import numpy as np
from pathlib import Path


from mol import Molecule, Atom

# -----------------------------
# Data structures
# -----------------------------

_DATA_DIR = Path(__file__).resolve().parent / "data"

_BASIS_FILES = {
    "STO-3G": _DATA_DIR / "sto-3g.json",
    "sto-3g": _DATA_DIR / "sto-3g.json",
    "sto3g":  _DATA_DIR / "sto-3g.json",
    "STO-6G": _DATA_DIR / "sto-6g.json",
    "sto-6g": _DATA_DIR / "sto-6g.json",
    "sto6g":  _DATA_DIR / "sto-6g.json",
    "6-21G":  _DATA_DIR / "6-21g.json",
    "6-21g":  _DATA_DIR / "6-21g.json",
    "621g":   _DATA_DIR / "6-21g.json",
    "3-21G":  _DATA_DIR / "3-21g.json",
    "3-21g":  _DATA_DIR / "3-21g.json",
    "321g":   _DATA_DIR / "3-21g.json",
}

@dataclass(frozen=True)
class PrimitiveGTO:
    alpha: float
    coeff: float
    center: np.ndarray  # (3,) bohr

    def __post_init__(self):
        c = np.asarray(self.center, dtype=float)
        if c.shape != (3,):
            raise ValueError(f"PrimitiveGTO.center must be shape (3,), got {c.shape}")
        object.__setattr__(self, "center", c)

@dataclass(frozen=True)
class ContractedGTO:
    """
    One contracted Gaussian basis function with a given angular momentum L.
    L = 0 -> s
    L = 1 -> p  (NOTE: one shell yields 3 functions px,py,pz later in integrals)
    L = 2 -> d, etc.
    """
    L: int
    primitives: Tuple[PrimitiveGTO, ...]
    atom_index: int
    shell_label: str  # e.g. "1s", "2p", ...
    basis_name: str   # e.g. "STO-3G"

# -----------------------------
# JSON loading
# -----------------------------

def load_basis_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# -----------------------------
# Helpers: interpret shell types if needed
# -----------------------------

_SHELL_TO_L = {
    "s": 0,
    "p": 1,
    "d": 2,
    "f": 3,
    "g": 4,
}

def _as_float_list(x) -> List[float]:
    # Basis JSON often stores numbers as strings
    return [float(v) for v in x]

# -----------------------------
# Parse Basis Set Exchange-like JSON
# -----------------------------
# Expected shape (typical):
# {
#   "name": "STO-3G",
#   "elements": {
#      "1": {
#         "electron_shells": [
#            {
#              "angular_momentum": [0],
#              "exponents": ["3.42", "0.62", "0.16"],
#              "coefficients": [["0.15","0.53","0.44"]]
#            }
#         ]
#      },
#      "2": { ... }
#   }
# }

def _build_from_bse_json(mol: Molecule, data: Dict[str, Any]) -> List[ContractedGTO]:
    name = data.get("name", "UNKNOWN")
    elements = data.get("elements", None)
    if elements is None:
        raise KeyError("BSE-style JSON must contain key 'elements'.")

    basis: List[ContractedGTO] = []

    for a_idx, atom in enumerate(mol.atoms):
        z_key = str(atom.Z)
        if z_key not in elements:
            raise ValueError(f"Element Z={atom.Z} not found in basis JSON.")
        el = elements[z_key]
        shells = el.get("electron_shells", [])
        if not shells:
            raise ValueError(f"No electron_shells found for Z={atom.Z}.")

        for ishell, shell in enumerate(shells):
            ft = shell.get("function_type", "gto").lower()
            if ft not in {"gto", "gto_spherical", "gto_cartesian"}:
                raise ValueError(f"Unsupported function_type={ft} for Z={atom.Z}")
            
            # angular_momentum is often a list (e.g. [0] for s, [1] for p)
            am_list = shell["angular_momentum"]
            # exponents: list of strings
            exps = _as_float_list(shell["exponents"])
            # coefficients: list of contractions; STO-3G typically one contraction
            coeff_blocks = shell["coefficients"]  # list of blocks
            # Convert all coefficient blocks to float lists
            coeff_blocks_f = [_as_float_list(block) for block in coeff_blocks]

            # Helper: add one contracted function for a given L and coeff list
            def _add_contracted(L: int, coeffs: List[float], label_extra: str = "") -> None:
                if L != 0:
                    return  # ignore p,d,... for now (until integrals support them)
                if len(exps) != len(coeffs):
                    raise ValueError(
                        f"Mismatch exponents vs coefficients length (Z={atom.Z}, L={L})."
                    )
                primitives = tuple(
                    PrimitiveGTO(alpha=alpha, coeff=coeff, center=atom.R)
                    for alpha, coeff in zip(exps, coeffs)
                )
                sym = atom.symbol if atom.symbol is not None else f"Z{atom.Z}"
                shell_label = f"{sym}[{a_idx}] shell={ishell} L={L}{label_extra}"

                basis.append(
                    ContractedGTO(
                        L=int(L),
                        primitives=primitives,
                        atom_index=a_idx,
                        shell_label=shell_label,
                        basis_name=name,
                    )
                )

            # Case A: single angular momentum (e.g. pure s or pure p)
            # Then coeff_blocks may represent segmented contractions: one AO per block.
            if len(am_list) == 1:
                L = int(am_list[0])
                for k, coeffs in enumerate(coeff_blocks_f):
                    # label contraction index if more than one
                    extra = "" if len(coeff_blocks_f) == 1 else f":c{k}"
                    _add_contracted(L, coeffs, label_extra=extra)

            # Case B: combined shell like sp: angular_momentum [0,1]
            # Commonly coeff_blocks_f has one block per L (s then p),
            # or segmented groups: (s,p),(s,p),...
            else:
                nL = len(am_list)
                if len(coeff_blocks_f) % nL != 0:
                    raise ValueError(
                        f"Cannot map coefficients to angular_momentum for Z={atom.Z}: "
                        f"len(coeff_blocks)={len(coeff_blocks_f)} not multiple of len(am_list)={nL}."
                    )
                n_contr = len(coeff_blocks_f) // nL
                for c in range(n_contr):
                    for j, L in enumerate(am_list):
                        coeffs = coeff_blocks_f[c * nL + j]
                        extra = "" if n_contr == 1 else f":c{c}"
                        _add_contracted(int(L), coeffs, label_extra=extra)

    return basis

# -----------------------------
# Parse a simpler "custom" JSON layout (fallback)
# -----------------------------
# Example custom layout (one possibility):
# {
#   "name": "STO-3G",
#   "by_Z": {
#     "1": [{"L":0, "exponents":[...], "coefficients":[...]}],
#     "6": [{"L":0,...},{"L":1,...}]
#   }
# }

def _build_from_custom_json(mol: Molecule, data: Dict[str, Any]) -> List[ContractedGTO]:
    name = data.get("name", "UNKNOWN")
    byZ = data.get("by_Z", None)
    if byZ is None:
        raise KeyError("Custom JSON must contain key 'by_Z'.")

    basis: List[ContractedGTO] = []
    for a_idx, atom in enumerate(mol.atoms):
        z_key = str(atom.Z)
        if z_key not in byZ:
            raise ValueError(f"Element Z={atom.Z} not found in basis JSON (by_Z).")

        for shell in byZ[z_key]:
            L = int(shell["L"])
            exps = _as_float_list(shell["exponents"])
            coeffs = _as_float_list(shell["coefficients"])
            if len(exps) != len(coeffs):
                raise ValueError("Mismatch exponents vs coefficients length in custom shell.")

            primitives = tuple(
                PrimitiveGTO(alpha=alpha, coeff=coeff, center=atom.R)
                for alpha, coeff in zip(exps, coeffs)
            )
            shell_label = shell.get("label", f"L={L}")
            basis.append(
                ContractedGTO(L=L, primitives=primitives, atom_index=a_idx,
                              shell_label=shell_label, basis_name=name)
            )

    return basis

# -----------------------------
# Public API
# -----------------------------

def build_basis_from_json(mol: Molecule, json_path: str) -> List[ContractedGTO]:
    """
    Build AO basis for a molecule from a JSON basis set file.
    Supports:
      - Basis Set Exchange-like JSON (preferred)
      - simple custom JSON with key 'by_Z' (fallback)
    """
    data = load_basis_json(json_path)

    if "elements" in data:
        return _build_from_bse_json(mol, data)
    elif "by_Z" in data:
        return _build_from_custom_json(mol, data)
    else:
        raise ValueError(
            "Unrecognized basis JSON format. Expected keys: 'elements' or 'by_Z'."
        )

def build_basis(mol: Molecule, name: str = "STO-3G") -> List[ContractedGTO]:
    key = name.strip()
    if key not in _BASIS_FILES:
        raise ValueError(f"Unknown basis '{name}'. Known: {sorted(set(_BASIS_FILES.keys()))}")
    json_path = str(_BASIS_FILES[key])
    basis = build_basis_from_json(mol, json_path)
    return basis

def basis_summary(basis: List[ContractedGTO]) -> str:
    lines = []
    for mu, bf in enumerate(basis):
        lines.append(
            f"AO {mu:3d}: basis={bf.basis_name:6s} atom={bf.atom_index:2d} "
            f"L={bf.L} shell={bf.shell_label} nprim={len(bf.primitives)}"
        )
    return "\n".join(lines)

def assert_s_only(basis: List[ContractedGTO]) -> None:
    bad = [i for i,bf in enumerate(basis) if bf.L != 0]
    if bad:
        raise ValueError(f"Non-s functions present at indices {bad}. Integrals are s-only.")

#example usage:
# mol = Molecule([...])
# basis = build_basis(mol, "STO-3G")
# print(basis_summary(basis))
# bf = basis[i] will give you the i-th ContractedGTO
# Access primitives via bf.primitives[i] with i in range(len(bf.primitives))
# basis is a list of ContractedGTO objects 
# ContractedGTO has attributes L, primitives, atom_index, shell_label, basis_name
# PrimitiveGTO has attributes alpha, coeff, center

