#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np

from mol import Molecule
from basis import build_basis
from scf import rhf_scf, SCFOptions


# ----------------------------
# Utilities for logging
# ----------------------------

def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def append_csv(path: Path, row: Dict[str, Any], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writerow(row)

def estimate_Re_quadratic(R: np.ndarray, E: np.ndarray, i_min: int):
    """
    Quadratic refinement of minimum using points i_min-1, i_min, i_min+1.
    Returns (Re_est, Emin_est) or (None, None) if not possible.
    """
    if i_min <= 0 or i_min >= len(R) - 1:
        return None, None  # can't fit at the boundary

    x = R[i_min - 1 : i_min + 2]
    y = E[i_min - 1 : i_min + 2]

    # Fit y = a x^2 + b x + c
    a, b, c = np.polyfit(x, y, deg=2)

    if abs(a) < 1e-20:
        return None, None

    Re = -b / (2 * a)
    Emin = a * Re**2 + b * Re + c
    return float(Re), float(Emin)

def slug_species(species: str) -> str:
    s = species.strip().lower()
    s = s.replace("+", "plus")
    s = s.replace("^", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace(" ", "")
    return s

# ----------------------------
# Build diatomic molecules
# ----------------------------

def make_diatomic(
    species: str,
    R_angstrom: float,
) -> Tuple[Molecule, str]:
    """
    Build a Molecule for a supported diatomic at distance R (in Å).
    Returns (mol, label).
    """
    sp = species.lower().replace(" ", "")

    if sp in {"h2", "h_2"}:
        # H2: neutral, 2 electrons (closed shell)
        mol = Molecule.from_angstrom(
            atoms=[("H", 1, [0.0, 0.0, 0.0]), ("H", 1, [0.0, 0.0, R_angstrom])],
            charge=0
        )
        label = f"H2_R={R_angstrom:.4f}A"

    elif sp in {"heh+", "hehplus", "heh"}:
        # HeH+: total Z = 3, charge +1 => 2 electrons (closed shell)
        mol = Molecule.from_angstrom(
            atoms=[("He", 2, [0.0, 0.0, 0.0]), ("H", 1, [0.0, 0.0, R_angstrom])],
            charge=+1
        )
        label = f"HeHplus_R={R_angstrom:.4f}A"

    elif sp in {"he2++", "he2+2", "he2^2+", "he2_2+"}:
        # He2^{2+}: total Z = 4, charge +2 => 2 electrons (closed shell)
        mol = Molecule.from_angstrom(
            atoms=[("He", 2, [0.0, 0.0, 0.0]), ("He", 2, [0.0, 0.0, R_angstrom])],
            charge=+2
        )
        label = f"He2pp_R={R_angstrom:.4f}A"

    elif sp in {"h-", "hm"}:
        # H-: total Z = 1, charge -1 => 2 electrons (closed shell)
        mol = Molecule.from_angstrom(
            atoms=[("H", 1, [0.0, 0.0, 0.0])],
            charge=-1
        )
        label = f"Hminus_R={R_angstrom:.4f}A"

    else:
        raise ValueError(
            f"Unsupported species='{species}'. Use: H2, HeH+, or He2++."
        )

    return mol, label


# ----------------------------
# Main scan routine
# ----------------------------

def run_scan(
    species: str,
    basis_list: List[str],
    R_values: np.ndarray,
    outdir: Path,
    opts: SCFOptions,
) -> None:
    """
    For each basis and each R:
      1) build molecule
      2) build basis
      3) run RHF SCF
      4) save JSON run record (full history)
      5) append summary CSV row
    """
    ensure_dir(outdir)

    sp = slug_species(species)
    csv_path = outdir / f"{sp}_scan_summary.csv"
    best_csv = outdir / f"{sp}_best_R.csv"
    fieldnames = [
        "timestamp",
        "species",
        "basis",
        "R_angstrom",
        "charge",
        "n_electrons",
        "nbf",
        "converged",
        "n_iter",
        "E_elec",
        "E_nuc",
        "E_tot",
        "json_file",
    ]

    run_stamp = timestamp()
    best_csv = outdir / f"{sp}_best_R.csv"
    best_fieldnames = [
        "timestamp", "species", "basis",
        "Rmin_grid", "Emin_grid",
        "Re_quad", "Emin_quad",
    ]

    # Overwrite CSVs for this species on each run
    with csv_path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    with best_csv.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=best_fieldnames).writeheader()

    for basis_name in basis_list:
        R_collected = []
        E_collected = []
        for R in R_values:
            mol, label = make_diatomic(species, float(R))

            # Build basis (your basis.py should filter out L>0 for now)
            basis = build_basis(mol, basis_name)
            nbf = len(basis)

            # Run SCF
            res = rhf_scf(mol, basis, opts)
            
            # Collect for best R analysis
            R_collected.append(float(R))
            E_collected.append(float(res.E_tot))

            # Build run record (JSON)
            record = {
                "timestamp": run_stamp,
                "label": label,
                "engine": "our_rhf",
                "inputs": {
                    "species": species,
                    "basis": basis_name,
                    "R_angstrom": float(R),
                    "charge": mol.charge,
                    "atoms_bohr": [
                        {"Z": a.Z, "symbol": a.symbol, "R": a.R.tolist()} for a in mol.atoms
                    ],
                    "scf_options": asdict(opts),
                },
                "results": {
                    "converged": bool(res.converged),
                    "n_iter": int(res.n_iter),
                    "E_elec": float(res.E_elec),
                    "E_nuc": float(res.Enuc),
                    "E_tot": float(res.E_tot),
                    "eps": res.eps.tolist(),
                    "nbf": int(nbf),
                },
                "history": res.history,
            }

            # Save JSON file per run
            json_name = f"{label}_{basis_name}_R_{R}.json"
            json_path = outdir / "runs" / json_name
            save_json(json_path, record)

            # Append CSV summary row
            row = {
                "timestamp": run_stamp,
                "species": species,
                "basis": basis_name,
                "R_angstrom": float(R),
                "charge": mol.charge,
                "n_electrons": mol.n_electrons(),
                "nbf": int(nbf),
                "converged": bool(res.converged),
                "n_iter": int(res.n_iter),
                "E_elec": float(res.E_elec),
                "E_nuc": float(res.Enuc),
                "E_tot": float(res.E_tot),
                "json_file": str(json_path),
            }
            append_csv(csv_path, row, fieldnames)

            print(
                f"[{species:6s}] basis={basis_name:7s} R={R:6.3f} Å  "
                f"nbf={nbf:2d}  it={res.n_iter:2d}  "
                f"E_tot={res.E_tot:+.12f}  conv={res.converged}"
            )
        # Analyze best R for this basis
        R_arr = np.array(R_collected, dtype=float)
        E_arr = np.array(E_collected, dtype=float)

        i_min = int(np.argmin(E_arr))
        Rmin_grid = float(R_arr[i_min])
        Emin_grid = float(E_arr[i_min])

        Re_quad, Emin_quad = estimate_Re_quadratic(R_arr, E_arr, i_min)

        print(f"\n== Best R for {species} / {basis_name} ==")
        print(f"Grid minimum:  R = {Rmin_grid:.6f} Å   E = {Emin_grid:+.12f} Eh")
        if Re_quad is not None:
            print(f"Quad estimate: Re = {Re_quad:.6f} Å   E = {Emin_quad:+.12f} Eh")
        else:
            print("Quad estimate: (not available; minimum at boundary)")

        best_row = {
            "timestamp": run_stamp,
            "species": species,
            "basis": basis_name,
            "Rmin_grid": Rmin_grid,
            "Emin_grid": Emin_grid,
            "Re_quad": "" if Re_quad is None else Re_quad,
            "Emin_quad": "" if Emin_quad is None else Emin_quad,
        }
        append_csv(best_csv, best_row, best_fieldnames)
        print()



def main():
    ap = argparse.ArgumentParser(description="Geometry scan for diatomics using our RHF code.")
    ap.add_argument("--species", default="HeH+", help="Diatomic: H2, HeH+, or He2++")
    ap.add_argument("--basis", nargs="+", default=["STO-3G", "STO-6G", "3-21G", "6-21G"],
                    help="Basis set names as recognized by build_basis()")
    ap.add_argument("--rmin", type=float, default=0.5, help="Minimum R (Å)")
    ap.add_argument("--rmax", type=float, default=3.0, help="Maximum R (Å)")
    ap.add_argument("--npts", type=int, default=21, help="Number of R tested")
    ap.add_argument("--outdir", default="scan_output", help="Output directory")
    ap.add_argument("--maxiter", type=int, default=50)
    ap.add_argument("--e_tol", type=float, default=1e-10)
    ap.add_argument("--p_tol", type=float, default=1e-8)
    ap.add_argument("--damping", type=float, default=0.0)
    ap.add_argument("--quiet", action="store_true", help="Disable SCF per-iteration printing")
    args = ap.parse_args()

    R_values = np.linspace(args.rmin, args.rmax, args.npts)
    outdir = Path(args.outdir)

    opts = SCFOptions(
        max_iter=args.maxiter,
        e_tol=args.e_tol,
        p_tol=args.p_tol,
        damping=args.damping,
        verbose=(not args.quiet),
    )

    run_scan(
        species=args.species,
        basis_list=args.basis,
        R_values=R_values,
        outdir=outdir,
        opts=opts,
    )


if __name__ == "__main__":
    main()
